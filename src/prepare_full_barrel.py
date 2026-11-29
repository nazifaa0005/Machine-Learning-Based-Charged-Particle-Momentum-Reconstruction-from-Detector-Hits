
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "working"
PROCESSED = ROOT / "data" / "processed" / "events"

BARREL_VOLUMES = [8, 13, 17]
SECTOR_WIDTH = 60
OVERLAP = 10


def prepare_full_barrel(event_id):

    hits = pd.read_csv(RAW / f"{event_id}-hits.csv")

    truth = pd.read_csv(
        RAW / f"{event_id}-truth.csv",
        usecols=["hit_id", "particle_id"]
    )

    print("Original detector hits:", len(hits))

    # Select barrel detector
    hits = hits[
        hits["volume_id"].isin(BARREL_VOLUMES)
    ].copy()

    # Calculate cylindrical coordinates
    hits["r"] = np.hypot(hits["x"], hits["y"])
    hits["phi"] = np.arctan2(hits["y"], hits["x"])
    hits["phi_deg"] = np.degrees(hits["phi"])

    print("Full barrel hits:", len(hits))

    output = PROCESSED / event_id
    output.mkdir(parents=True, exist_ok=True)

    barrel_truth = truth[
        truth["hit_id"].isin(hits["hit_id"])
    ]

    hits.to_csv(output / "barrel_hits.csv", index=False)
    barrel_truth.to_csv(
        output / "barrel_truth.csv", index=False
    )

    total_sector_hits = 0
    covered_hits = set()

    # Divide barrel into six overlapping sectors
    for sector_id in range(6):

        center = sector_id * SECTOR_WIDTH

        relative_phi = (
            (hits["phi_deg"] - center + 180) % 360
        ) - 180

        mask = relative_phi.abs() <= (
            SECTOR_WIDTH / 2 + OVERLAP
        )

        sector_hits = hits.loc[mask].copy()

        sector_hits["sector_id"] = sector_id
        sector_hits["phi_local"] = np.radians(
            relative_phi.loc[mask]
        )

        sector_hits["is_core"] = (
            (relative_phi.loc[mask] >= -30)
            & (relative_phi.loc[mask] < 30)
        )

        sector_truth = truth[
            truth["hit_id"].isin(sector_hits["hit_id"])
        ].copy()

        sector_output = output / f"sector_{sector_id}"
        sector_output.mkdir(parents=True, exist_ok=True)

        sector_hits.to_csv(
            sector_output / "hits.csv", index=False
        )

        sector_truth.to_csv(
            sector_output / "truth.csv", index=False
        )

        total_sector_hits += len(sector_hits)
        covered_hits.update(sector_hits["hit_id"])

        print(
            f"Sector {sector_id}: "
            f"center={center} degrees, "
            f"hits={len(sector_hits)}, "
            f"core={sector_hits['is_core'].sum()}"
        )

    print("\nPREPROCESSING SUMMARY")
    print("Event:", event_id)
    print("Unique barrel hits:", len(hits))
    print("Unique covered hits:", len(covered_hits))
    print("Total hits including overlap:", total_sector_hits)
    print("Duplicate entries:", total_sector_hits - len(covered_hits))
    print("Uncovered hits:", len(hits) - len(covered_hits))
    print("Coverage (%):", 100 * len(covered_hits) / len(hits))
    print("Preprocessing completed.")


if __name__ == "__main__":

    parser = argparse.ArgumentParser()
    parser.add_argument("--event", type=int, default=1000)
    args = parser.parse_args()

    prepare_full_barrel(f"event{args.event:09d}")
