
from itertools import product
import numpy as np
import pandas as pd

from build_candidate_edges import LAYERS

# 1. Load data
nodes = pd.read_csv(
    "data/processed/graph_nodes.csv"
)

truth = pd.read_csv(
    "data/processed/tracking_truth.csv"
)

truth_map = truth.set_index(
    "hit_id"
)["particle_id"]

nodes["particle_id"] = nodes["hit_id"].map(
    truth_map
)

# 2. Define parameter combinations
phi_thresholds = [
    0.001,
    0.0015,
    0.0025,
    0.004
]

z0_thresholds = [
    50,
    100,
    150,
    250
]

configs = list(product(
    phi_thresholds,
    z0_thresholds
))

counts = {
    config: {
        "edges": 0,
        "positive": 0
    }
    for config in configs
}

eligible_true = 0

# 3. Examine detector layer pairs
for i in range(len(LAYERS)):

    source = nodes[
        nodes["layer_index"] == i
    ]

    for gap in [1, 2]:

        j = i + gap

        if j >= len(LAYERS):
            continue

        target = nodes[
            nodes["layer_index"] == j
        ]

        if source.empty or target.empty:
            continue

        sr = source["r"].to_numpy()[:, None]
        tr = target["r"].to_numpy()[None, :]

        sz = source["z"].to_numpy()[:, None]
        tz = target["z"].to_numpy()[None, :]

        sp = source["phi"].to_numpy()[:, None]
        tp = target["phi"].to_numpy()[None, :]

        dr = tr - sr
        dz = tz - sz

        dphi = (tp - sp + np.pi) % (
            2 * np.pi
        ) - np.pi

        outward = dr > 0

        safe_dr = np.where(
            outward, dr, np.nan
        )

        phi_slope = np.abs(
            dphi / safe_dr
        )

        z0 = np.abs(
            sz - sr * dz / safe_dr
        )

        # 4. Identify genuine connections
        source_pid = source[
            "particle_id"
        ].to_numpy()[:, None]

        target_pid = target[
            "particle_id"
        ].to_numpy()[None, :]

        true_mask = (
            (source_pid == target_pid)
            & (source_pid != 0)
            & outward
        )

        eligible_true += int(
            true_mask.sum()
        )

        # 5. Test every threshold combination
        for phi_max, z0_max in configs:

            valid = (
                outward
                & (phi_slope < phi_max)
                & (z0 < z0_max)
            )

            counts[(phi_max, z0_max)][
                "edges"
            ] += int(valid.sum())

            counts[(phi_max, z0_max)][
                "positive"
            ] += int(
                (valid & true_mask).sum()
            )

        print(
            f"Processed layers {i} -> {j}",
            flush=True
        )

# 6. Calculate evaluation metrics
results = []

for (phi_max, z0_max), values in counts.items():

    total = values["edges"]
    positive = values["positive"]

    results.append({
        "phi_max": phi_max,
        "z0_max": z0_max,
        "total_edges": total,
        "positive_edges": positive,
        "recall_pct":
            100 * positive / eligible_true,
        "purity_pct":
            100 * positive / total if total else 0
    })

results = pd.DataFrame(results)

results = results.sort_values(
    ["recall_pct", "total_edges"],
    ascending=[False, True]
)

# 7. Display and save results
print("\nEligible true edges:", eligible_true)

print("\nPARAMETER SWEEP RESULTS:")
print(results.round(4).to_string(index=False))

results.to_csv(
    "outputs/graph_parameter_sweep.csv",
    index=False
)

print("\nParameter sweep completed.")
