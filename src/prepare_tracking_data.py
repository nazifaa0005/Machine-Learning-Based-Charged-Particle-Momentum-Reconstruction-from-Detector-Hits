
from pathlib import Path
import numpy as np
import pandas as pd

# 1. Load the original event
folder = Path("data/working")
event = "event000001000"

hits = pd.read_csv(folder / f"{event}-hits.csv")
truth = pd.read_csv(folder / f"{event}-truth.csv")

# 2. Select barrel volumes
data = hits[
    hits["volume_id"].isin([8, 13, 17])
].copy()

# 3. Calculate geometric features
data["r"] = np.hypot(data["x"], data["y"])

data["phi"] = np.arctan2(
    data["y"], data["x"]
)

data["phi_deg"] = np.degrees(data["phi"])

# 4. Select a 60-degree angular sector
data = data[
    data["phi_deg"].between(-30, 30)
].copy()

# 5. Save input data WITHOUT truth labels
output = Path("data/processed")
output.mkdir(parents=True, exist_ok=True)

data.to_csv(
    output / "tracking_hits.csv",
    index=False
)

# 6. Prepare separate evaluation labels
labels = data[["hit_id"]].merge(
    truth[["hit_id", "particle_id"]],
    on="hit_id",
    validate="one_to_one"
)

labels.to_csv(
    output / "tracking_truth.csv",
    index=False
)

# 7. Display summary
print("Selected hits:", len(data))

print("Noise hits:",
      (labels["particle_id"] == 0).sum())

print("Unique particles:",
      labels.loc[
          labels["particle_id"] != 0,
          "particle_id"
      ].nunique())

print("\nHITS PER VOLUME:")
print(data.groupby("volume_id").size())

print("\nHITS PER LAYER:")
print(data.groupby(
    ["volume_id", "layer_id"]
).size())

print("\nTracking data saved successfully.")
