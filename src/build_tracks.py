
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components


def build_tracks(nodes, edges, min_hits=3):

    nodes = nodes.reset_index(drop=True).copy()

    n_nodes = len(nodes)

    # Map hit IDs to node positions
    hit_map = pd.Series(
        np.arange(n_nodes),
        index=nodes["hit_id"]
    )

    source = edges["source_hit_id"].map(hit_map)
    target = edges["target_hit_id"].map(hit_map)

    if source.isna().any() or target.isna().any():
        raise ValueError("Unknown hit ID in edges.")

    source = source.to_numpy(dtype=int)
    target = target.to_numpy(dtype=int)

    # 1. Construct the sparse graph
    adjacency = coo_matrix(
        (
            np.ones(len(edges), dtype=np.int8),
            (source, target)
        ),
        shape=(n_nodes, n_nodes)
    ).tocsr()

    # 2. Find connected groups of hits
    n_components, labels = connected_components(
        adjacency,
        directed=False
    )

    nodes["component_id"] = labels

    # 3. Calculate the size of each component
    sizes = nodes.groupby(
        "component_id"
    ).size()

    valid_components = sizes[
        sizes >= min_hits
    ].index

    # 4. Assign unique track IDs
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

    # Track ID 0 means unassigned
    tracks = nodes[
        nodes["track_id"] != 0
    ].copy()

    tracks = tracks.sort_values(
        ["track_id", "layer_index", "r"]
    )

    return nodes, tracks


if __name__ == "__main__":

    nodes = pd.read_csv(
        "data/processed/graph_nodes.csv"
    )

    edges = pd.read_csv(
        "data/processed/baseline_edges.csv"
    )

    assigned, tracks = build_tracks(
        nodes,
        edges,
        min_hits=3
    )

    # Calculate track lengths
    track_sizes = tracks.groupby(
        "track_id"
    ).size()

    # Save outputs
    output = Path("data/processed")
    output.mkdir(parents=True, exist_ok=True)

    assigned.to_csv(
        output / "baseline_hit_assignments.csv",
        index=False
    )

    tracks.to_csv(
        output / "baseline_tracks.csv",
        index=False
    )

    print("TRACK RECONSTRUCTION RESULTS")
    print("-" * 40)

    print("Total input hits:", len(nodes))

    print("Reconstructed tracks:",
          tracks["track_id"].nunique())

    print("Hits assigned to tracks:",
          len(tracks))

    print("Unassigned hits:",
          len(nodes) - len(tracks))

    print("Hit assignment rate (%):",
          round(100 * len(tracks) / len(nodes), 2))

    print("\nTRACK LENGTH STATISTICS:")
    print(track_sizes.describe())

    print("\nTRACK LENGTH DISTRIBUTION:")
    print(track_sizes.value_counts().sort_index())

    print("\nTracks saved successfully.")
