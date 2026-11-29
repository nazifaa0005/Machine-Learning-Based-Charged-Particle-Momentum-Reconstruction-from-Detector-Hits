
from pathlib import Path
from itertools import combinations
import argparse
import json
import numpy as np
import pandas as pd

from build_candidate_edges import build_candidate_edges

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "events"


def count_eligible_edges(nodes, truth):

    merged = nodes[
        ["hit_id", "layer_index", "r"]
    ].merge(
        truth,
        on="hit_id",
        validate="one_to_one"
    )

    merged = merged[merged["particle_id"] != 0]

    count = 0

    for _, group in merged.groupby("particle_id"):

        values = group[
            ["layer_index", "r"]
        ].sort_values(
            ["layer_index", "r"]
        ).to_numpy()

        for a, b in combinations(values, 2):

            gap = b[0] - a[0]

            if 1 <= gap <= 2 and b[1] > a[1]:
                count += 1

    return count


def build_event_graphs(event_id):

    event_path = DATA / event_id
    summary = []

    for sector_id in range(6):

        print(f"\nProcessing sector {sector_id}")

        sector_path = event_path / f"sector_{sector_id}"

        hits = pd.read_csv(sector_path / "hits.csv")

        truth = pd.read_csv(
            sector_path / "truth.csv",
            dtype={"particle_id": "int64"}
        )

        # Generate candidate connections
        nodes, edges = build_candidate_edges(
            hits,
            phi_slope_max=0.0025,
            z0_max=100.0,
            max_layer_gap=2
        )

        # Create rotation-normalized coordinates
        nodes["x_local"] = (
            nodes["r"] * np.cos(nodes["phi_local"])
        )

        nodes["y_local"] = (
            nodes["r"] * np.sin(nodes["phi_local"])
        )

        # Label candidate edges
        particle_map = truth.set_index(
            "hit_id"
        )["particle_id"]

        source_pid = edges[
            "source_hit_id"
        ].map(particle_map)

        target_pid = edges[
            "target_hit_id"
        ].map(particle_map)

        if source_pid.isna().any() or target_pid.isna().any():
            raise ValueError("Missing truth information.")

        edges["label"] = (
            (source_pid == target_pid)
            & (source_pid != 0)
        ).astype("int8")

        # Calculate graph metrics
        positive = int(edges["label"].sum())
        negative = len(edges) - positive

        eligible = count_eligible_edges(nodes, truth)

        recall = positive / eligible if eligible else 0
        purity = positive / len(edges) if len(edges) else 0

        metrics = {
            "event_id": event_id,
            "sector_id": sector_id,
            "nodes": len(nodes),
            "candidate_edges": len(edges),
            "positive_edges": positive,
            "negative_edges": negative,
            "eligible_true_edges": eligible,
            "candidate_recall": recall,
            "candidate_purity": purity
        }

        # Save graph
        nodes.to_csv(
            sector_path / "nodes.csv",
            index=False
        )

        edges.to_csv(
            sector_path / "edges.csv",
            index=False
        )

        with open(sector_path / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=4)

        summary.append(metrics)

        print("Nodes:", len(nodes))
        print("Candidate edges:", len(edges))
        print("Positive edges:", positive)
        print("Negative edges:", negative)
        print(f"Candidate recall: {recall * 100:.2f}%")
        print(f"Candidate purity: {purity * 100:.2f}%")
        print("Sector graph saved.")

        del nodes, edges, hits, truth

    results = pd.DataFrame(summary)

    results.to_csv(
        event_path / "graph_summary.csv",
        index=False
    )

    print("\nFULL BARREL GRAPH SUMMARY")

    print(results.to_string(index=False))

    print("\nTotal node entries:",
          results["nodes"].sum())

    print("Total candidate edge entries:",
          results["candidate_edges"].sum())

    print("Total positive edge entries:",
          results["positive_edges"].sum())

    print("\nGraph generation completed.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--event",
        type=int,
        default=1000
    )

    args = parser.parse_args()

    build_event_graphs(f"event{args.event:09d}")
