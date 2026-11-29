
from pathlib import Path
import pandas as pd

from build_tracks import build_tracks
from evaluate_tracks import evaluate_tracks


# Project paths
ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
OUTPUTS = ROOT / "outputs"

OUTPUTS.mkdir(parents=True, exist_ok=True)


# 1. Load existing data
nodes = pd.read_csv(
    DATA / "graph_nodes.csv"
)

edges = pd.read_csv(
    DATA / "labelled_edges.csv"
)

truth = pd.read_csv(
    DATA / "tracking_truth.csv"
)


# 2. Retain only correct candidate edges
oracle_edges = edges[
    edges["label"] == 1
].copy()

print("ORACLE TEST")
print("-" * 45)

print("Total candidate edges:", len(edges))
print("Retained true edges:", len(oracle_edges))
print("Removed false edges:",
      len(edges) - len(oracle_edges))


# 3. Reconstruct tracks
assignments, tracks = build_tracks(
    nodes,
    oracle_edges,
    min_hits=3
)

print("\nRECONSTRUCTION RESULTS")

print("Reconstructed tracks:",
      tracks["track_id"].nunique())

print("Assigned hits:", len(tracks))

print("Unassigned hits:",
      len(nodes) - len(tracks))


# 4. Evaluate using both matching criteria
all_metrics = []

for threshold in [0.75, 0.50]:

    results, metrics = evaluate_tracks(
        assignments,
        truth,
        min_hits=3,
        purity_threshold=threshold,
        completeness_threshold=threshold
    )

    percentage = int(threshold * 100)

    print(f"\nORACLE EVALUATION — {percentage}/{percentage}")
    print("-" * 45)

    for key, value in metrics.items():

        if isinstance(value, float):
            print(f"{key}: {value * 100:.4f}%")
        else:
            print(f"{key}: {value}")

    results.to_csv(
        OUTPUTS / f"oracle_matches_{percentage}.csv",
        index=False
    )

    all_metrics.append({
        "model": "oracle",
        "purity_threshold": threshold,
        "completeness_threshold": threshold,
        **metrics
    })


# 5. Save results
assignments.to_csv(
    DATA / "oracle_hit_assignments.csv",
    index=False
)

tracks.to_csv(
    DATA / "oracle_tracks.csv",
    index=False
)

pd.DataFrame(all_metrics).to_csv(
    OUTPUTS / "oracle_metrics.csv",
    index=False
)

print("\nOracle test completed successfully.")
