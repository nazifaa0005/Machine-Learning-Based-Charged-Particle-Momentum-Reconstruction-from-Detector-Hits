
from pathlib import Path
import numpy as np
import pandas as pd


# Physical order of barrel layers
LAYERS = [
    (8, 2),
    (8, 4),
    (8, 6),
    (8, 8),
    (13, 2),
    (13, 4),
    (13, 6),
    (13, 8),
    (17, 2),
    (17, 4)
]


def build_candidate_edges(
    hits,
    phi_slope_max=0.0025,
    z0_max=100.0,
    max_layer_gap=2
):
    hits = hits.reset_index(drop=True).copy()

    # Calculate geometric features
    hits["r"] = np.hypot(hits["x"], hits["y"])
    hits["phi"] = np.arctan2(hits["y"], hits["x"])

    layer_map = {
        layer: i for i, layer in enumerate(LAYERS)
    }

    hits["layer_index"] = [
        layer_map[(v, l)]
        for v, l in zip(
            hits["volume_id"],
            hits["layer_id"]
        )
    ]

    edge_batches = []

    # Compare neighbouring detector layers
    for i in range(len(LAYERS)):

        source = hits[
            hits["layer_index"] == i
        ]

        for gap in range(1, max_layer_gap + 1):

            j = i + gap

            if j >= len(LAYERS):
                continue

            target = hits[
                hits["layer_index"] == j
            ]

            if source.empty or target.empty:
                continue

            # Radial separation
            dr = (
                target["r"].to_numpy()[None, :]
                - source["r"].to_numpy()[:, None]
            )

            # Angular separation
            dphi = (
                target["phi"].to_numpy()[None, :]
                - source["phi"].to_numpy()[:, None]
            )

            # Handle angular wraparound
            dphi = (dphi + np.pi) % (
                2 * np.pi
            ) - np.pi

            # Longitudinal separation
            dz = (
                target["z"].to_numpy()[None, :]
                - source["z"].to_numpy()[:, None]
            )

            # Avoid division by zero
            safe_dr = np.where(
                dr > 0, dr, np.nan
            )

            phi_slope = dphi / safe_dr

            z0 = (
                source["z"].to_numpy()[:, None]
                - source["r"].to_numpy()[:, None]
                * dz / safe_dr
            )

            # Apply geometric filters
            valid = (
                (dr > 0)
                & (np.abs(phi_slope) < phi_slope_max)
                & (np.abs(z0) < z0_max)
            )

            src_idx, dst_idx = np.where(valid)

            edges = pd.DataFrame({
                "source": source.index.to_numpy()[src_idx],
                "target": target.index.to_numpy()[dst_idx],
                "source_hit_id":
                    source["hit_id"].to_numpy()[src_idx],
                "target_hit_id":
                    target["hit_id"].to_numpy()[dst_idx],
                "dr": dr[src_idx, dst_idx],
                "dphi": dphi[src_idx, dst_idx],
                "dz": dz[src_idx, dst_idx],
                "phi_slope": phi_slope[src_idx, dst_idx],
                "z0": z0[src_idx, dst_idx],
                "layer_gap": gap
            })

            edge_batches.append(edges)

    if not edge_batches:
        raise ValueError("No candidate layer pairs found.")

    edges = pd.concat(
        edge_batches, ignore_index=True
    )

    return hits, edges


if __name__ == "__main__":

    hits = pd.read_csv(
        "data/processed/tracking_hits.csv"
    )

    nodes, edges = build_candidate_edges(hits)

    output = Path("data/processed")

    nodes.to_csv(
        output / "graph_nodes.csv",
        index=False
    )

    edges.to_csv(
        output / "candidate_edges.csv",
        index=False
    )

    print("Total nodes:", len(nodes))
    print("Candidate edges:", len(edges))

    print(
        "Average outgoing edges per node:",
        round(len(edges) / len(nodes), 2)
    )

    print("\nEDGES BY LAYER GAP:")
    print(edges.groupby("layer_gap").size())

    print("\nSAMPLE EDGES:")
    print(edges.head().to_string(index=False))

    print("\nCandidate graph saved successfully.")

