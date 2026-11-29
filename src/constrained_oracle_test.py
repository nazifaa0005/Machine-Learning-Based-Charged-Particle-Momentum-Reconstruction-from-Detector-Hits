
from pathlib import Path
import pandas as pd

from build_tracks import build_tracks
from evaluate_tracks import evaluate_tracks

ROOT = Path(__file__).resolve().parents[1]

DATA = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

def select_best_edges(
    edges,
    threshold=0.5,
    prefer_adjacent=True
):

    candidates = edges[
        edges["score"] >= threshold
    ].copy()

    if prefer_adjacent:

        candidates = candidates.sort_values(
            ["score", "layer_gap", "source", "target"],
            ascending=[False, True, True, True]
        )

    else:

        candidates = candidates.sample(
            frac=1,
            random_state=42
        ).sort_values(
            "score",
            ascending=False,
            kind="stable"
        )

    used_sources = set()
    used_targets = set()

    selected_indices = []

    for row in candidates.itertuples():

        if row.source in used_sources:
            continue

        if row.target in used_targets:
            continue

        selected_indices.append(row.Index)

        used_sources.add(row.source)
        used_targets.add(row.target)

    return candidates.loc[
        selected_indices
    ].copy()


def select_edges_per_gap(edges, threshold=0.5):

    selected_batches = []

    for gap in sorted(edges["layer_gap"].unique()):

        gap_edges = edges[
            edges["layer_gap"] == gap
        ].copy()

        selected = select_best_edges(
            gap_edges,
            threshold=threshold,
            prefer_adjacent=True
        )

        selected_batches.append(selected)

    return pd.concat(
        selected_batches,
        ignore_index=True
    )


if __name__ == "__main__":

    nodes = pd.read_csv(
        DATA / "graph_nodes.csv"
    )

    edges = pd.read_csv(
        DATA / "labelled_edges.csv"
    )

    truth = pd.read_csv(
        DATA / "tracking_truth.csv"
    )

    # Perfect edge classification
    edges["score"] = edges["label"].astype(float)


    configurations = {

        "unrestricted": edges[
            edges["score"] >= 0.5
        ].copy(),

        "constrained": select_best_edges(
            edges,
            prefer_adjacent=False
        ),

        "gap_prioritized": select_best_edges(
            edges,
            prefer_adjacent=True
        ),

        "per_gap": select_edges_per_gap(
            edges,
            threshold=0.5
        )
    }


    all_metrics = []

    for name, selected in configurations.items():

        print(f"\nORACLE: {name.upper()}")
        print("-" * 45)

        print("Selected edges:", len(selected))

        print("\nEdges by layer gap:")
        print(selected.groupby("layer_gap").size())

        assignments, tracks = build_tracks(
            nodes,
            selected,
            min_hits=3
        )

        print("\nReconstructed tracks:",
              tracks["track_id"].nunique())

        print("Assigned hits:", len(tracks))

        for threshold in [0.75, 0.50]:

            results, metrics = evaluate_tracks(
                assignments,
                truth,
                min_hits=3,
                purity_threshold=threshold,
                completeness_threshold=threshold
            )

            percentage = int(threshold * 100)

            print(f"\nMATCHING: {percentage}/{percentage}")

            for key, value in metrics.items():

                if isinstance(value, float):
                    print(f"{key}: {value * 100:.4f}%")
                else:
                    print(f"{key}: {value}")

            all_metrics.append({
                "method": name,
                "selected_edges": len(selected),
                "purity_threshold": threshold,
                "completeness_threshold": threshold,
                **metrics
            })

    OUTPUTS.mkdir(exist_ok=True)

    pd.DataFrame(all_metrics).to_csv(
        OUTPUTS / "constrained_oracle_metrics.csv",
        index=False
    )

    print("\nConstrained oracle test completed.")