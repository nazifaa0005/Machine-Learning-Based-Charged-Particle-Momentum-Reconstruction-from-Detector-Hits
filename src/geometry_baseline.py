
from pathlib import Path
import numpy as np
import pandas as pd


def score_edges(edges):

    edges = edges.copy()

    # Angular consistency
    phi_cost = (
        edges["phi_slope"] / 0.0025
    ) ** 2

    # Collision-origin consistency
    z0_cost = (
        edges["z0"] / 100.0
    ) ** 2

    # Penalize skipped detector layers
    gap_cost = 0.25 * (
        edges["layer_gap"] - 1
    )

    # Total geometric cost
    edges["cost"] = (
        phi_cost + z0_cost + gap_cost
    )

    return edges


def select_edges(edges, max_cost=0.5):

    # Reject high-cost connections
    candidates = edges[
        edges["cost"] <= max_cost
    ].copy()

    # Process lowest-cost connections first
    candidates = candidates.sort_values(
        "cost"
    )

    used_sources = set()
    used_targets = set()

    selected_indices = []

    for row in candidates.itertuples():

        source = row.source
        target = row.target

        # Allow at most one outgoing connection
        if source in used_sources:
            continue

        # Allow at most one incoming connection
        if target in used_targets:
            continue

        selected_indices.append(row.Index)

        used_sources.add(source)
        used_targets.add(target)

    return candidates.loc[
        selected_indices
    ].copy()


if __name__ == "__main__":

    edges = pd.read_csv(
        "data/processed/candidate_edges.csv"
    )

    scored = score_edges(edges)

    selected = select_edges(
        scored,
        max_cost=0.5
    )

    output = Path("data/processed")

    selected.to_csv(
        output / "baseline_edges.csv",
        index=False
    )

    print("Original candidate edges:",
          len(edges))

    print("Edges passing cost threshold:",
          (scored["cost"] <= 0.5).sum())

    print("Selected baseline edges:",
          len(selected))

    print("\nSELECTED EDGE COST STATISTICS:")
    print(selected["cost"].describe())

    print("\nSELECTED EDGES BY LAYER GAP:")
    print(selected.groupby("layer_gap").size())

    print("\nSAMPLE SELECTED EDGES:")
    print(selected.head().to_string(index=False))

    print("\nBaseline edges saved successfully.")
