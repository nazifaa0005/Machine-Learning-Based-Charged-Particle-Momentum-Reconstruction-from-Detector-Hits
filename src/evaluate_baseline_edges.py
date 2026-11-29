
from pathlib import Path
import pandas as pd

# Load selected baseline edges
selected = pd.read_csv(
    "data/processed/baseline_edges.csv"
)

# Load candidate edges with truth labels
labelled = pd.read_csv(
    "data/processed/labelled_edges.csv"
)

# Match selected edges with their true labels
evaluated = selected.merge(
    labelled[
        ["source_hit_id", "target_hit_id", "label"]
    ],
    on=["source_hit_id", "target_hit_id"],
    how="left",
    validate="one_to_one"
)

if evaluated["label"].isna().any():
    raise ValueError("Missing edge labels.")

# Count correct and incorrect predictions
tp = int((evaluated["label"] == 1).sum())
fp = int((evaluated["label"] == 0).sum())

# Available true candidate edges
candidate_true = int(labelled["label"].sum())

# Total eligible true edges from Step 17
eligible_true = 13104

fn = eligible_true - tp

# Calculate metrics
precision = tp / (tp + fp) if tp + fp else 0
recall = tp / eligible_true

candidate_recall = (
    tp / candidate_true if candidate_true else 0
)

f1 = (
    2 * precision * recall / (precision + recall)
    if precision + recall else 0
)

# Display results
print("GEOMETRY BASELINE EVALUATION")
print("-" * 40)

print("Selected edges:", len(selected))
print("True positives:", tp)
print("False positives:", fp)
print("False negatives:", fn)

print("\nPrecision (%):", round(precision * 100, 4))
print("Recall (%):", round(recall * 100, 4))
print("F1 score (%):", round(f1 * 100, 4))

print(
    "Candidate-level recall (%):",
    round(candidate_recall * 100, 4)
)

# Save evaluation metrics
results = pd.DataFrame([{
    "model": "geometry_baseline",
    "selected_edges": len(selected),
    "true_positives": tp,
    "false_positives": fp,
    "false_negatives": fn,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "candidate_recall": candidate_recall
}])

Path("outputs").mkdir(exist_ok=True)

results.to_csv(
    "outputs/baseline_edge_metrics.csv",
    index=False
)

print("\nBaseline evaluation saved successfully.")
