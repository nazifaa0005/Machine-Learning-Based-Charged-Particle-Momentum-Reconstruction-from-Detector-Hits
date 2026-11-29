
from pathlib import Path
import numpy as np
import pandas as pd

# 1. Load the event
folder = Path("data/working")
event = "event000001000"

hits = pd.read_csv(folder / f"{event}-hits.csv")
truth = pd.read_csv(folder / f"{event}-truth.csv")
particles = pd.read_csv(folder / f"{event}-particles.csv")

# 2. Keep the three barrel volumes
data = hits[hits["volume_id"].isin([8, 13, 17])].merge(
    truth[["hit_id", "particle_id"]],
    on="hit_id",
    validate="one_to_one"
)

# 3. Find particles with enough detector hits
stats = (
    data[data["particle_id"] != 0]
    .groupby("particle_id")
    .agg(
        n_hits=("hit_id", "size"),
        n_volumes=("volume_id", "nunique")
    )
    .reset_index()
)

stats = stats.merge(
    particles[["particle_id", "px", "py", "q"]],
    on="particle_id"
)

stats["pt_true"] = np.hypot(stats["px"], stats["py"])

# 4. Select suitable charged particles
eligible = stats[
    (stats["n_hits"] >= 8)
    & (stats["n_volumes"] == 3)
    & (stats["q"] != 0)
    & (stats["pt_true"].between(0.5, 3.0))
]

selected = eligible.sample(n=25, random_state=42)

# 5. Preserve every selected particle's hits
sample = data[
    data["particle_id"].isin(selected["particle_id"])
].merge(
    selected[["particle_id", "pt_true", "q"]],
    on="particle_id"
)

# 6. Save the sample
output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

sample.to_csv(output / "physics_tracks.csv", index=False)

print("Selected particles:", sample["particle_id"].nunique())
print("Total selected hits:", len(sample))
print("Volumes:", sorted(sample["volume_id"].unique()))
print("Saved to:", output / "physics_tracks.csv")
