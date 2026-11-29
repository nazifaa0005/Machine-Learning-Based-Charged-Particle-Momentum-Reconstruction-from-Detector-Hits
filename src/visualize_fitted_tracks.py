
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load detector hits and fitted circle parameters
data = pd.read_csv(
    "data/processed/physics_tracks.csv"
)

results = pd.read_csv(
    "outputs/momentum_results.csv"
)

fig, ax = plt.subplots(figsize=(10, 10))

colors = plt.cm.turbo(
    np.linspace(0, 1, len(results))
)

for i, (_, row) in enumerate(results.iterrows()):

    particle_id = results["particle_id"].iloc[i]

    track = data[
        data["particle_id"] == particle_id
    ].copy()

    xc = row["xc_mm"]
    yc = row["yc_mm"]
    radius = row["radius_mm"]

    # Calculate angular positions around circle centre
    angles = np.arctan2(
        track["y"].to_numpy() - yc,
        track["x"].to_numpy() - xc
    )

    # Find the observed circular arc
    angles = np.sort(angles)

    gaps = np.diff(
        np.r_[angles, angles[0] + 2 * np.pi]
    )

    cut = np.argmax(gaps)

    start = angles[(cut + 1) % len(angles)]
    end = angles[cut]

    if end < start:
        end += 2 * np.pi

    theta = np.linspace(start, end, 200)

    # Generate fitted curve
    x_fit = xc + radius * np.cos(theta)
    y_fit = yc + radius * np.sin(theta)

    # Plot measured detector hits
    ax.scatter(
        track["x"],
        track["y"],
        color=colors[i],
        s=25,
        zorder=3
    )

    # Plot fitted trajectory
    ax.plot(
        x_fit,
        y_fit,
        color=colors[i],
        linewidth=1.5,
        alpha=0.85
    )

ax.scatter(
    0, 0,
    color="black",
    marker="+",
    s=100,
    label="Detector origin"
)

ax.set_xlabel("X (mm)")
ax.set_ylabel("Y (mm)")
ax.set_title("TrackML - Fitted Particle Trajectories")
ax.set_aspect("equal")
ax.grid(alpha=0.2)
ax.legend()

plt.tight_layout()

Path("outputs").mkdir(exist_ok=True)

plt.savefig(
    "outputs/fitted_tracks_xy.png",
    dpi=200,
    bbox_inches="tight"
)

print("Fitted trajectories plotted:", len(results))
print("Visualization saved successfully.")

plt.show()
