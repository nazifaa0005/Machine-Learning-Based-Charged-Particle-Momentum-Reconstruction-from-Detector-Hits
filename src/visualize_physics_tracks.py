
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# 1. Load our prepared physics sample
data = pd.read_csv("data/processed/physics_tracks.csv")

# 2. Create the plotting area
fig, ax = plt.subplots(figsize=(10, 10))

# 3. Assign a different colour to each particle
colors = plt.cm.turbo(
    [i / 24 for i in range(25)]
)

# 4. Plot each particle's hits
for i, (particle_id, track) in enumerate(
    data.groupby("particle_id")
):
    ax.scatter(
        track["x"],
        track["y"],
        color=colors[i],
        s=25,
        label=f"Track {i + 1}"
    )

# 5. Mark the detector origin
ax.scatter(0, 0, color="black", marker="+", s=100)

# 6. Configure the plot
ax.set_xlabel("X (mm)")
ax.set_ylabel("Y (mm)")
ax.set_title("TrackML - 25 True Particle Tracks")
ax.set_aspect("equal")
ax.grid(alpha=0.2)
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1))

plt.tight_layout()

# 7. Save the visualization
Path("outputs").mkdir(exist_ok=True)

plt.savefig(
    "outputs/physics_tracks_xy.png",
    dpi=200,
    bbox_inches="tight"
)

print("Particles plotted:", data["particle_id"].nunique())
print("Hits plotted:", len(data))
print("Visualization saved successfully.")

plt.show()
