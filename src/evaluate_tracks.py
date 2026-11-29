
from pathlib import Path
import pandas as pd


def evaluate_tracks(
    assignments,
    truth,
    min_hits=3,
    purity_threshold=0.75,
    completeness_threshold=0.75
):

    # 1. Combine predictions with truth
    data = assignments[
        ["hit_id", "track_id"]
    ].merge(
        truth[["hit_id", "particle_id"]],
        on="hit_id",
        how="left",
        validate="one_to_one"
    )

    if data["particle_id"].isna().any():
        raise ValueError("Missing truth labels.")

    # 2. Count true hits per particle
    true_sizes = data[
        data["particle_id"] != 0
    ].groupby("particle_id").size()

    eligible_particles = true_sizes[
        true_sizes >= min_hits
    ]

    # 3. Examine each reconstructed track
    results = []

    reconstructed = data[
        data["track_id"] != 0
    ]

    for track_id, group in reconstructed.groupby(
        "track_id"
    ):

        n_hits = len(group)

        # Exclude noise from particle matching
        particle_counts = group.loc[
            group["particle_id"] != 0,
            "particle_id"
        ].value_counts()

        if particle_counts.empty:

            matched_particle = 0
            matched_hits = 0
            purity = 0.0
            completeness = 0.0

        else:

            matched_particle = int(
                particle_counts.index[0]
            )

            matched_hits = int(
                particle_counts.iloc[0]
            )

            purity = matched_hits / n_hits

            completeness = (
                matched_hits
                / true_sizes.loc[matched_particle]
            )

        valid_match = (
            matched_particle in eligible_particles.index
            and purity >= purity_threshold
            and completeness >= completeness_threshold
        )

        results.append({
            "track_id": track_id,
            "n_hits": n_hits,
            "matched_particle_id": matched_particle,
            "matched_hits": matched_hits,
            "purity": purity,
            "completeness": completeness,
            "valid_match": valid_match
        })

    columns = [
        "track_id",
        "n_hits",
        "matched_particle_id",
        "matched_hits",
        "purity",
        "completeness",
        "valid_match"
    ]

    results = pd.DataFrame(
        results, columns=columns
    )

    # 4. Prevent duplicate successful matches
    results["successful_match"] = False

    valid = results[
        results["valid_match"]
    ].sort_values(
        ["matched_hits", "purity", "completeness"],
        ascending=False
    )

    unique_matches = valid.drop_duplicates(
        "matched_particle_id"
    )

    results.loc[
        unique_matches.index,
        "successful_match"
    ] = True

    # 5. Calculate overall metrics
    total_tracks = len(results)

    successful = int(
        results["successful_match"].sum()
    )

    fake_tracks = total_tracks - successful

    efficiency = (
        successful / len(eligible_particles)
        if len(eligible_particles) else 0
    )

    fake_rate = (
        fake_tracks / total_tracks
        if total_tracks else 0
    )

    metrics = {
        "eligible_true_particles":
            len(eligible_particles),

        "reconstructed_tracks":
            total_tracks,

        "successful_tracks":
            successful,

        "fake_tracks":
            fake_tracks,

        "mean_track_purity":
            results["purity"].mean(),

        "mean_track_completeness":
            results["completeness"].mean(),

        "tracking_efficiency":
            efficiency,

        "fake_track_rate":
            fake_rate
    }

    return results, metrics


if __name__ == "__main__":

    assignments = pd.read_csv(
        "data/processed/baseline_hit_assignments.csv"
    )

    truth = pd.read_csv(
        "data/processed/tracking_truth.csv"
    )

    results, metrics = evaluate_tracks(
        assignments,
        truth
    )

    print("BASELINE TRACK EVALUATION")
    print("-" * 40)

    for key, value in metrics.items():

        if isinstance(value, float):
            print(
                f"{key}: {value * 100:.4f}%"
            )
        else:
            print(f"{key}: {value}")

    Path("outputs").mkdir(exist_ok=True)

    results.to_csv(
        "outputs/baseline_track_matches.csv",
        index=False
    )

    pd.DataFrame([metrics]).to_csv(
        "outputs/baseline_track_metrics.csv",
        index=False
    )

    print("\nTrack evaluation saved successfully.")
