
from pathlib import Path
import argparse
import shutil
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed" / "events"
OUTPUT = ROOT / "data" / "kaggle_dataset"

NODE_FEATURES = [
    "x_local", "y_local", "z", "r",
    "phi_local", "layer_index", "volume_id"
]

EDGE_FEATURES = [
    "dr", "dphi", "dz",
    "phi_slope", "z0", "layer_gap"
]

NODE_SCALE = np.array([
    1000, 1000, 3000, 1000,
    1, 9, 17
], dtype=np.float32)

EDGE_SCALE = np.array([
    1000, 1, 3000,
    0.0025, 100, 2
], dtype=np.float32)


def convert_event(event_id):

    event_path = DATA / event_id
    output_path = OUTPUT / event_id

    output_path.mkdir(parents=True, exist_ok=True)

    print(f"\nConverting {event_id}")

    total_original = 0
    total_compressed = 0

    for sector_id in range(6):

        print(f"\nSector {sector_id}")

        sector_path = event_path / f"sector_{sector_id}"

        nodes_path = sector_path / "nodes.csv"
        edges_path = sector_path / "edges.csv"

        nodes = pd.read_csv(nodes_path)
        edges = pd.read_csv(edges_path)

        # Normalized node features
        x = nodes[NODE_FEATURES].to_numpy(
            dtype=np.float32
        ) / NODE_SCALE

        # Normalized edge features
        edge_attr = edges[EDGE_FEATURES].to_numpy(
            dtype=np.float32
        ) / EDGE_SCALE

        # Graph connectivity
        edge_index = edges[
            ["source", "target"]
        ].to_numpy(dtype=np.int32).T

        # Edge classification targets
        y = edges["label"].to_numpy(
            dtype=np.uint8
        )

        # Original detector hit IDs
        hit_id = nodes["hit_id"].to_numpy(
            dtype=np.int64
        )

        is_core = nodes["is_core"].to_numpy(
            dtype=bool
        )

        # Validate graph connectivity
        assert edge_index.min() >= 0
        assert edge_index.max() < len(nodes)

        assert np.array_equal(
            hit_id[edge_index[0]],
            edges["source_hit_id"].to_numpy()
        )

        assert np.array_equal(
            hit_id[edge_index[1]],
            edges["target_hit_id"].to_numpy()
        )

        assert np.isfinite(x).all()
        assert np.isfinite(edge_attr).all()

        assert len(y) == edge_index.shape[1]
        assert np.isin(y, [0, 1]).all()

        # Save compressed numerical arrays
        destination = (
            output_path / f"sector_{sector_id}.npz"
        )

        np.savez_compressed(
            destination,
            x=x,
            edge_index=edge_index,
            edge_attr=edge_attr,
            y=y,
            hit_id=hit_id,
            is_core=is_core
        )

        original_size = (
            nodes_path.stat().st_size
            + edges_path.stat().st_size
        )

        compressed_size = destination.stat().st_size

        total_original += original_size
        total_compressed += compressed_size

        print("Node features:", x.shape)
        print("Edge index:", edge_index.shape)
        print("Edge features:", edge_attr.shape)
        print("Labels:", y.shape)
        print("Positive edges:", int(y.sum()))

        print(
            f"Original size: "
            f"{original_size / 1024**2:.2f} MB"
        )

        print(
            f"Compressed size: "
            f"{compressed_size / 1024**2:.2f} MB"
        )

        del nodes, edges, x, edge_attr
        del edge_index, y, hit_id, is_core

    # Preserve original data for track evaluation
    for filename in [
        "barrel_hits.csv",
        "barrel_truth.csv",
        "graph_summary.csv"
    ]:
        shutil.copy2(
            event_path / filename,
            output_path / filename
        )

    # Preserve particle momentum information
    shutil.copy2(
        ROOT / "data" / "working"
        / f"{event_id}-particles.csv",
        output_path / "particles.csv"
    )

    print("\nCONVERSION SUMMARY")
    print("Event:", event_id)

    print(
        f"Original graph size: "
        f"{total_original / 1024**2:.2f} MB"
    )

    print(
        f"Compressed graph size: "
        f"{total_compressed / 1024**2:.2f} MB"
    )

    print(
        f"Size reduction: "
        f"{100 * (1 - total_compressed / total_original):.2f}%"
    )

    print("Conversion completed.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--event", type=int, default=1000
    )

    args = parser.parse_args()

    convert_event(f"event{args.event:09d}")
