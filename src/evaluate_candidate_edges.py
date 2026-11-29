
from itertools import combinations

import numpy as np
import pandas as pd

# 1. Load nodes, edges and truth labels
nodes = pd.read_csv(
    "data/processed/graph_nodes.csv"
)

edges = pd.read_csv(
    "data/processed/candidate_edges.csv"
)

truth = pd.read_csv(
    "data/processed/tracking_truth.csv"
)

# 2. Match each hit with its true particle
truth_map = truth.set_index(
    "hit_id"
)["particle_id"]

source_pid = edges["source_hit_id"].map(truth_map)
target_pid = edges["target_hit_id"].map(truth_map)

if source_pid.isna().any() or target_pid.isna().any():
    raise ValueError("Missing truth labels.")

# 3. Label candidate edges
edges["label"] = (
    (source_pid == target_pid)
    & (source_pid != 0)
).astype("int8")

positive = int(edges["label"].sum())
negative = len(edges) - positive

# 4. Find all eligible true edges independently
nodes["particle_id"] = nodes["hit_id"].map(truth_map)

true_pairs = set()

for _, track in nodes[
    nodes["particle_id"] != 0
].groupby("particle_id"):

    records = list(
        track[
            ["hit_id", "layer_index", "r"]
        ].itertuples(index=False, name=None)
    )

    for a, b in combinations(records, 2):

        # Arrange hits in outward layer order
        if a[1] > b[1]:
            a, b = b, a

        gap = b[1] - a[1]

        if 1 <= gap <= 2 and b[2] > a[2]:
            true_pairs.add((a[0], b[0]))

# 5. Identify retained true edges
positive_edges = edges[edges["label"] == 1]

retained_pairs = set(zip(
    positive_edges["source_hit_id"],
    positive_edges["target_hit_id"]
))

retained = len(true_pairs & retained_pairs)
missed = len(true_pairs) - retained

purity = positive / len(edges) if len(edges) else 0

recall = (
    retained / len(true_pairs)
    if true_pairs else 0
)

# 6. Display results
print("CANDIDATE EDGE EVALUATION")
print("-" * 40)

print("Total candidate edges:", len(edges))
print("Positive edges:", positive)
print("Negative edges:", negative)

print("\nEligible true edges:", len(true_pairs))
print("Retained true edges:", retained)
print("Missed true edges:", missed)

print("\nEdge purity (%):", round(purity * 100, 4))
print("Edge recall (%):", round(recall * 100, 4))

if positive:
    print("Negative-to-positive ratio:",
          round(negative / positive, 2))

# 7. Compare performance by layer gap
print("\nRESULTS BY LAYER GAP:")

for gap, group in edges.groupby("layer_gap"):

    print("\nLayer gap:", gap)
    print("Total edges:", len(group))
    print("Positive edges:", int(group["label"].sum()))
    print("Purity (%):",
          round(group["label"].mean() * 100, 4))

# 8. Save labelled edges for later GNN training
edges.to_csv(
    "data/processed/labelled_edges.csv",
    index=False
)

print("\nLabelled edges saved successfully.")
