
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# Load data
nodes = pd.read_csv(
    "data/processed/graph_nodes.csv"
)

tracks = pd.read_csv(
    "data/processed/baseline_tracks.csv"
)

matches = pd.read_csv(
    "outputs/baseline_track_matches.csv"
)

output = Path("outputs")
output.mkdir(exist_ok=True)

# Select tracks for readable visualization
successful_ids = matches.loc[
    matches["successful_match"] == True,
    "track_id"
].tolist()

failed_ids = matches.loc[
    matches["successful_match"] == False,
    "track_id"
].tolist()

rng = np.random.default_rng(42)

sample_ids = rng.choice(
    tracks["track_id"].unique(),
    size=min(40, tracks["track_id"].nunique()),
    replace=False
)

fig, axes = plt.subplots(
    1, 3,
    figsize=(21, 8),
    facecolor="#0b1020"
)

# Configure plot appearance
for ax in axes:

    ax.set_facecolor("#0b1020")

    ax.scatter(
        nodes["x"],
        nodes["y"],
        s=1,
        color="white",
        alpha=0.12
    )

    ax.set_aspect("equal")

    ax.set_xlabel("X (mm)", color="white")
    ax.set_ylabel("Y (mm)", color="white")

    ax.tick_params(colors="white")

    for spine in ax.spines.values():
        spine.set_color("#64748b")

    ax.grid(alpha=0.08)


# Plot 1: Raw hits
axes[0].set_title(
    "Raw Detector Hits",
    color="white",
    fontsize=15
)


# Plot 2: Sample reconstructed tracks
colors = plt.cm.turbo(
    np.linspace(0, 1, len(sample_ids))
)

for track_id, color in zip(sample_ids, colors):

    track = tracks[
        tracks["track_id"] == track_id
    ].sort_values("layer_index")

    axes[1].plot(
        track["x"],
        track["y"],
        marker="o",
        markersize=3,
        linewidth=1.2,
        color=color,
        alpha=0.85
    )

axes[1].set_title(
    "Geometry-Based Reconstruction\n"
    "(40 sampled tracks)",
    color="white",
    fontsize=15
)


# Plot 3: Compare successful and failed tracks
for ids, color, label in [
    (successful_ids, "#22c55e", "Successful"),
    (failed_ids, "#ef4444", "Unsuccessful")
]:

    selected_ids = rng.choice(
        ids,
        size=min(15, len(ids)),
        replace=False
    )

    for i, track_id in enumerate(selected_ids):

        track = tracks[
            tracks["track_id"] == track_id
        ].sort_values("layer_index")

        axes[2].plot(
            track["x"],
            track["y"],
            marker="o",
            markersize=3,
            linewidth=1.3,
            color=color,
            alpha=0.8,
            label=label if i == 0 else None
        )

axes[2].set_title(
    "Truth-Verified Track Comparison\n"
    "(Up to 15 tracks per category)",
    color="white",
    fontsize=15
)

axes[2].legend(
    facecolor="#1e293b",
    labelcolor="white"
)

fig.suptitle(
    "Particle Tracking — Geometry Baseline",
    color="white",
    fontsize=20
)

plt.tight_layout()

plt.savefig(
    output / "baseline_track_visualization.png",
    dpi=200,
    facecolor=fig.get_facecolor(),
    bbox_inches="tight"
)

plt.show()

print("Baseline visualization saved successfully.")
