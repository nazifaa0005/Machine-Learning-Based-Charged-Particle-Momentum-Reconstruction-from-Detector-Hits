from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parent
DATA = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"
DEMO_PATH = APP_DIR / "demo_tracks_revised.csv"
CHECKPOINT_PATH = APP_DIR / "best_gnn_3events.pt"
LAYERS = [
    (8, 2), (8, 4), (8, 6), (8, 8),
    (13, 2), (13, 4), (13, 6), (13, 8),
    (17, 2), (17, 4),
]
TRACK_COLUMNS = ["track_id", "layer_index", "r", "x", "y", "z"]
NODE_DIM, EDGE_DIM, HIDDEN_DIM = 7, 6, 64


def build_full_barrel_tracks(
    nodes,
    edges,
    min_hits=3
):

    nodes = nodes.reset_index(drop=True).copy()

    n_nodes = len(nodes)

    hit_map = pd.Series(
        np.arange(n_nodes),
        index=nodes["hit_id"]
    )

    source = edges["source_hit_id"].map(hit_map)
    target = edges["target_hit_id"].map(hit_map)

    if source.isna().any() or target.isna().any():
        raise ValueError("Unknown detector hit ID")

    source = source.to_numpy(dtype=int)
    target = target.to_numpy(dtype=int)

    adjacency = coo_matrix(
        (
            np.ones(len(edges), dtype=np.int8),
            (source, target)
        ),
        shape=(n_nodes, n_nodes)
    ).tocsr()

    n_components, labels = connected_components(
        adjacency,
        directed=False
    )

    nodes["component_id"] = labels

    sizes = nodes.groupby(
        "component_id"
    ).size()

    valid_components = sizes[
        sizes >= min_hits
    ].index

    track_map = {
        component: track_id
        for track_id, component in enumerate(
            valid_components,
            start=1
        )
    }

    nodes["track_id"] = (
        nodes["component_id"]
        .map(track_map)
        .fillna(0)
        .astype(int)
    )

    tracks = nodes[
        nodes["track_id"] != 0
    ].copy()

    tracks = tracks.sort_values([
        "track_id", "layer_index", "r"
    ])

    return nodes, tracks

def add_edge_geometry(predictions, nodes):

    edges = predictions.copy()

    lookup = nodes.set_index("hit_id")

    source = lookup.loc[
        edges["source_hit_id"]
    ]

    target = lookup.loc[
        edges["target_hit_id"]
    ]

    dr = (
        target["r"].to_numpy()
        - source["r"].to_numpy()
    )

    dphi = (
        target["phi"].to_numpy()
        - source["phi"].to_numpy()
    )

    dphi = (
        (dphi + np.pi) % (2 * np.pi)
    ) - np.pi

    dz = (
        target["z"].to_numpy()
        - source["z"].to_numpy()
    )

    safe_dr = np.where(dr > 0, dr, np.nan)

    edges["phi_slope"] = dphi / safe_dr
    edges["z_slope"] = dz / safe_dr

    edges = edges.dropna(
        subset=["phi_slope", "z_slope"]
    )

    return edges

def filter_consistent_triplets(
    edges,
    threshold=0.75,
    phi_tolerance=0.0003,
    z_tolerance=0.15,
    top_k=3
):

    candidates = edges[
        edges["score"] >= threshold
    ].copy()

    candidates = candidates.sort_values(
        "score",
        ascending=False
    ).reset_index(drop=True)

    candidates["edge_id"] = np.arange(
        len(candidates)
    )

    # Limit competing connections to reduce
    # the number of triplet combinations

    incoming = candidates.groupby(
        "target_hit_id",
        sort=False
    ).head(top_k)

    outgoing = candidates.groupby(
        "source_hit_id",
        sort=False
    ).head(top_k)

    triplets = incoming.merge(
        outgoing,
        left_on="target_hit_id",
        right_on="source_hit_id",
        suffixes=("_ab", "_bc")
    )

    triplets["phi_difference"] = np.abs(
        triplets["phi_slope_ab"]
        - triplets["phi_slope_bc"]
    )

    triplets["z_difference"] = np.abs(
        triplets["z_slope_ab"]
        - triplets["z_slope_bc"]
    )

    consistent = triplets[
        (
            triplets["phi_difference"]
            <= phi_tolerance
        )
        & (
            triplets["z_difference"]
            <= z_tolerance
        )
    ]

    supported_ids = np.union1d(
        consistent["edge_id_ab"],
        consistent["edge_id_bc"]
    )

    selected = candidates[
        candidates["edge_id"].isin(
            supported_ids
        )
    ].copy()

    return selected


@st.cache_resource
def load_model(checkpoint_path, modified_ns):
    import torch
    import torch.nn as nn
    from torch_geometric.nn import SAGEConv

    class ParticleGraphSAGE(nn.Module):

        def __init__(self):

            super().__init__()

            self.conv1 = SAGEConv(
                NODE_DIM, HIDDEN_DIM
            )

            self.conv2 = SAGEConv(
                HIDDEN_DIM, HIDDEN_DIM
            )

            self.dropout = nn.Dropout(0.1)

            self.decoder = nn.Sequential(
                nn.Linear(
                    2 * HIDDEN_DIM + EDGE_DIM,
                    HIDDEN_DIM
                ),
                nn.ReLU(),
                nn.Dropout(0.1),
                nn.Linear(HIDDEN_DIM, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )

        def encode(self, x, edge_index):

            h = self.conv1(x, edge_index)
            h = torch.relu(h)
            h = self.dropout(h)

            h = self.conv2(h, edge_index)
            h = torch.relu(h)

            return h

        def decode(self, h, edge_index, edge_attr):

            source = edge_index[0]
            target = edge_index[1]

            features = torch.cat([
                h[source],
                h[target],
                edge_attr
            ], dim=1)

            return self.decoder(features).squeeze(-1)

    model = ParticleGraphSAGE()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.eval(), torch



def score_sector(upload, model, torch):
    upload.seek(0)
    with np.load(upload, allow_pickle=False) as graph:
        hit_ids = graph["hit_id"]
        x = torch.from_numpy(graph["x"]).float()
        edge_index = torch.from_numpy(graph["edge_index"]).long()
        edge_attr = torch.from_numpy(graph["edge_attr"]).float()

    if (
        x.ndim != 2 or x.shape[1] != NODE_DIM
        or hit_ids.shape != (len(x),)
        or not np.issubdtype(hit_ids.dtype, np.integer)
        or len(np.unique(hit_ids)) != len(hit_ids)
        or edge_index.ndim != 2 or edge_index.shape[0] != 2
        or edge_attr.shape != (edge_index.shape[1], EDGE_DIM)
        or not torch.isfinite(x).all()
        or not torch.isfinite(edge_attr).all()
    ):
        raise ValueError(f"{upload.name} has invalid graph features or hit IDs.")

    if edge_index.numel() and (edge_index.min() < 0 or edge_index.max() >= len(x)):
        raise ValueError(f"{upload.name} has an edge referencing an invalid node.")

    retained = []
    with torch.inference_mode():
        message_edges = torch.cat([edge_index, edge_index.flip(0)], dim=1)
        embeddings = model.encode(x, message_edges)
        for start in range(0, edge_index.shape[1], 65536):
            pairs = edge_index[:, start:start + 65536]
            features = edge_attr[start:start + 65536]
            scores = torch.sigmoid(model.decode(embeddings, pairs, features))
            keep = scores >= 0.30
            if keep.any():
                source, target = pairs[:, keep].numpy()
                retained.append(pd.DataFrame({
                    "source_hit_id": hit_ids[source],
                    "target_hit_id": hit_ids[target],
                    "score": scores[keep].numpy(),
                }))

    if retained:
        return pd.concat(retained, ignore_index=True)
    return pd.DataFrame({
        "source_hit_id": pd.Series(dtype=hit_ids.dtype),
        "target_hit_id": pd.Series(dtype=hit_ids.dtype),
        "score": pd.Series(dtype="float32"),
    })


def reconstruct_upload(hit_file, sectors):
    hit_file.seek(0)
    nodes = pd.read_csv(
        hit_file,
        usecols=["hit_id", "x", "y", "z", "volume_id", "layer_id"],
        dtype={"hit_id": "int64"},
    )
    if nodes.empty or nodes["hit_id"].duplicated().any():
        raise ValueError("The hit CSV must contain unique hit IDs and at least one hit.")
    if not np.isfinite(nodes[["x", "y", "z"]].to_numpy(dtype=float)).all():
        raise ValueError("The hit CSV contains invalid coordinates.")

    layer_map = {layer: index for index, layer in enumerate(LAYERS)}
    try:
        nodes["layer_index"] = [
            layer_map[volume, layer]
            for volume, layer in zip(nodes["volume_id"], nodes["layer_id"])
        ]
    except KeyError as error:
        raise ValueError("The hit CSV must contain only supported barrel layers.") from error

    nodes["r"] = np.hypot(nodes["x"], nodes["y"])
    nodes["phi"] = np.arctan2(nodes["y"], nodes["x"])

    names = [sector.name for sector in sectors]
    if sorted(names) != [f"sector_{index}.npz" for index in range(6)]:
        raise ValueError("Upload one file each named sector_0.npz through sector_5.npz.")

    model, torch = load_model(str(CHECKPOINT_PATH), CHECKPOINT_PATH.stat().st_mtime_ns)
    progress = st.progress(0, text="Scoring sector graphs")
    parts = []
    for index, sector in enumerate(sorted(sectors, key=lambda file: file.name), start=1):
        parts.append(score_sector(sector, model, torch))
        progress.progress(index / 6, text=f"Scored {index} of 6 sectors")

    edges = (
        pd.concat(parts, ignore_index=True)
        .sort_values("score", ascending=False)
        .drop_duplicates(["source_hit_id", "target_hit_id"])
        .reset_index(drop=True)
    )
    geometry = add_edge_geometry(edges, nodes)
    supported = filter_consistent_triplets(
        geometry, threshold=0.80, phi_tolerance=0.0001, z_tolerance=0.05, top_k=2
    )
    _, tracks = build_full_barrel_tracks(nodes, supported, min_hits=3)
    return tracks[TRACK_COLUMNS]


def fit_track_pt(track):
    xy = track[["x", "y"]].to_numpy(dtype=float) / 1000.0
    if len(xy) < 3 or not np.isfinite(xy).all():
        return np.nan

    x, y = (xy - xy.mean(axis=0)).T
    design = np.column_stack([2 * x, 2 * y, np.ones(len(x))])
    params, _, rank, _ = np.linalg.lstsq(design, x**2 + y**2, rcond=None)
    if rank < 3:
        return np.nan

    cx, cy, offset = params
    radius_squared = cx**2 + cy**2 + offset
    if not np.isfinite(radius_squared) or radius_squared <= 0:
        return np.nan
    return 0.2998 * 2.0 * np.sqrt(radius_squared)



@st.cache_data
def read_demo(path, modified_ns):
    return pd.read_csv(path, usecols=TRACK_COLUMNS)


def show_tracks(tracks, mode):
    if tracks.empty:
        st.info("No tracks met the three-hit minimum.")
        return

    sizes = tracks.groupby("track_id").size().sort_values(ascending=False, kind="stable")
    track_id = st.selectbox(
        "Reconstructed track",
        sizes.index.tolist(),
        format_func=lambda track_id: f"Track {track_id} · {sizes[track_id]} hits",
        key=f"track_{mode}",
    )
    track = tracks.loc[tracks["track_id"].eq(track_id)].sort_values(["layer_index", "r"])
    pt = fit_track_pt(track)

    count, hit_count, momentum = st.columns(3)
    count.metric("Candidate tracks", f"{len(sizes):,}")
    hit_count.metric("Hits on selected track", len(track))
    momentum.metric("Estimated transverse momentum", f"{pt:.3f} GeV/c" if np.isfinite(pt) else "Unavailable")

    figure = go.Figure(go.Scatter3d(
        x=track["x"], y=track["y"], z=track["z"],
        mode="lines+markers",
        marker={"size": 5, "color": "#ec9d4c"},
        line={"width": 5, "color": "#ec9d4c"},
        hovertemplate="x %{x:.1f} mm<br>y %{y:.1f} mm<br>z %{z:.1f} mm<extra></extra>",
    ))
    figure.update_layout(
        height=560,
        margin={"l": 0, "r": 0, "t": 10, "b": 0},
        scene={
            "xaxis_title": "x (mm)", "yaxis_title": "y (mm)", "zaxis_title": "z (mm)",
            "aspectmode": "data",
        },
    )
    st.plotly_chart(figure, use_container_width=True)
    st.caption("Lines connect hits in detector-layer order. Momentum is estimated with a transverse circle fit at 2 T.")


@st.cache_data
def load_baseline_data():

    nodes = pd.read_csv(
        DATA / "graph_nodes.csv"
    )

    tracks = pd.read_csv(
        DATA / "baseline_tracks.csv"
    )

    metrics = pd.read_csv(
        OUTPUTS / "baseline_track_metrics.csv"
    )

    return nodes, tracks, metrics




def show_geometry_baseline():
    try:
        nodes, tracks, metrics = load_baseline_data()
    except (OSError, ValueError) as error:
        st.error(f"Could not open the geometry baseline files: {error}")
        return

    # Sidebar
    st.sidebar.header("Control Panel")

    st.sidebar.write("Dataset: TrackML")
    st.sidebar.write("Event: 000001000")
    st.sidebar.write("Method: Geometry baseline")

    view = st.sidebar.radio(
        "Visualization mode",
        [
            "Raw detector hits",
            "Reconstructed tracks",
            "Individual track"
        ]
    )

    n_tracks = st.sidebar.slider(
        "Number of displayed tracks",
        min_value=5,
        max_value=100,
        value=40
    )

    track_ids = sorted(
        tracks["track_id"].unique()
    )

    selected_track = st.sidebar.selectbox(
        "Select individual track",
        track_ids,
        disabled=not track_ids,
    )


    # Summary metrics
    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Detector hits",
        f"{len(nodes):,}"
    )

    col2.metric(
        "Reconstructed tracks",
        f"{len(track_ids):,}"
    )

    col3.metric(
        "Tracking efficiency",
        f"{metrics.iloc[0]['tracking_efficiency'] * 100:.2f}%"
    )

    col4.metric(
        "Mean track purity",
        f"{metrics.iloc[0]['mean_track_purity'] * 100:.2f}%"
    )


    # Interactive detector plot
    fig = go.Figure()

    fig.add_trace(
        go.Scattergl(
            x=nodes["x"],
            y=nodes["y"],
            mode="markers",
            name="Detector hits",
            marker=dict(
                size=3,
                color="#94a3b8",
                opacity=0.3
            ),
            customdata=nodes["hit_id"],
            hovertemplate=(
                "Hit ID: %{customdata}<br>"
                "X: %{x:.2f} mm<br>"
                "Y: %{y:.2f} mm"
                "<extra></extra>"
            )
        )
    )


    # Choose which tracks to display
    if view == "Reconstructed tracks":

        display_ids = (
            pd.Series(track_ids)
            .sample(
                n=min(n_tracks, len(track_ids)),
                random_state=42
            )
            .tolist()
        )

    elif view == "Individual track" and selected_track is not None:

        display_ids = [selected_track]

    else:

        display_ids = []


    # Draw reconstructed trajectories
    for track_id in display_ids:

        track = tracks[
            tracks["track_id"] == track_id
        ].sort_values("layer_index")

        fig.add_trace(
            go.Scatter(
                x=track["x"],
                y=track["y"],
                mode="lines+markers",
                name=f"Track {track_id}",
                line=dict(width=2),
                marker=dict(size=5),
                customdata=track["hit_id"],
                hovertemplate=(
                    f"Track: {track_id}<br>"
                    "Hit ID: %{customdata}<br>"
                    "X: %{x:.2f} mm<br>"
                    "Y: %{y:.2f} mm"
                    "<extra></extra>"
                )
            )
        )


    # Plot appearance
    fig.update_layout(
        template="plotly_dark",
        title=view + " — XY plane",
        height=650,
        xaxis_title="X (mm)",
        yaxis_title="Y (mm)",
        showlegend=view == "Individual track",
        dragmode="zoom"
    )

    fig.update_yaxes(
        scaleanchor="x",
        scaleratio=1
    )

    st.plotly_chart(
        fig,
        width="stretch"
    )


    # Individual track information
    if view == "Individual track" and selected_track is not None:

        track = tracks[
            tracks["track_id"] == selected_track
        ].sort_values("layer_index")

        st.subheader(
            f"Track {selected_track} — Details"
        )

        st.metric(
            "Number of hits",
            len(track)
        )

        st.dataframe(
            track[
                [
                    "hit_id",
                    "x",
                    "y",
                    "z",
                    "volume_id",
                    "layer_id"
                ]
            ],
            width="stretch"
        )


def main():
    st.set_page_config(
        page_title="Particle Track Reconstruction",
        page_icon="⚛️",
        layout="wide",
    )
    st.title("⚛️ Particle Track Reconstruction")
    st.caption("Detector hit visualization, particle tracking and momentum reconstruction")

    mode = st.sidebar.radio(
        "Reconstruction mode",
        ["Geometry baseline · Event 1000", "GraphSAGE example · Event 1004", "GraphSAGE upload and predict"],
    )

    if mode == "Geometry baseline · Event 1000":
        show_geometry_baseline()
        return

    if mode == "GraphSAGE example · Event 1004":
        if not DEMO_PATH.is_file():
            st.info("Place demo_tracks_revised.csv beside main.py to open the example.")
            return
        try:
            tracks = read_demo(str(DEMO_PATH), DEMO_PATH.stat().st_mtime_ns)
        except (OSError, ValueError) as error:
            st.error(f"Could not read the example: {error}")
            return
        show_tracks(tracks, "example")
        return

    st.caption("Use the barrel-hit CSV and six preprocessed sector graphs from the same event.")
    hit_file = st.file_uploader("Barrel-hit CSV", type=["csv"])
    sectors = st.file_uploader("Sector graphs (sector_0.npz to sector_5.npz)", type=["npz"], accept_multiple_files=True)
    ready = hit_file is not None and len(sectors) == 6 and CHECKPOINT_PATH.is_file()
    if not CHECKPOINT_PATH.is_file():
        st.info("Place best_gnn_3events.pt beside main.py to enable GraphSAGE prediction.")

    # File identity changes with each upload, including files with the same names.
    uploaded_files = ([hit_file] if hit_file is not None else []) + sectors
    upload_key = tuple(getattr(file, "file_id", id(file)) for file in uploaded_files)

    if st.button("Reconstruct tracks", type="primary", disabled=not ready):
        st.session_state.pop("prediction_result", None)
        try:
            tracks = reconstruct_upload(hit_file, sectors)
        except (ImportError, KeyError, OSError, RuntimeError, ValueError) as error:
            st.error(f"Prediction could not finish: {error}")
        else:
            st.session_state["prediction_result"] = (upload_key, tracks)

    result = st.session_state.get("prediction_result")
    if result is not None and result[0] == upload_key:
        show_tracks(result[1], "upload")


if __name__ == "__main__":
    main()
