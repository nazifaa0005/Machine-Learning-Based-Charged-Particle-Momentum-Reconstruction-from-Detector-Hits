
from pathlib import Path
import numpy as np
import pandas as pd
from circle_fit import fit_circle

# 1. Load our physics sample
data = pd.read_csv("data/processed/physics_tracks.csv")

# 2. Set the assumed magnetic field
B = 2.0  # Tesla

results = []
failed = []

# 3. Process each particle separately
for particle_id, track in data.groupby("particle_id"):

    try:
        # Fit a circle through the detector hits
        xc, yc, radius_mm, rmse = fit_circle(
            track["x"],
            track["y"]
        )

        if not np.isfinite(radius_mm) or radius_mm <= 0:
            raise ValueError("Invalid fitted radius")

        # Convert millimetres to metres
        radius_m = radius_mm / 1000

        # Retrieve true particle properties
        q = track["q"].iloc[0]
        pt_true = track["pt_true"].iloc[0]

        # Reconstruct transverse momentum
        pt_reco = 0.299792458 * abs(q) * B * radius_m

        # Calculate reconstruction errors
        abs_error = abs(pt_reco - pt_true)
        rel_error = (abs_error / pt_true) * 100

        results.append({
            "particle_id": particle_id,
            "n_hits": len(track),
            "xc_mm": xc,
            "yc_mm": yc,
            "radius_mm": radius_mm,
            "fit_rmse_mm": rmse,
            "pt_true": pt_true,
            "pt_reco": pt_reco,
            "absolute_error": abs_error,
            "relative_error_pct": rel_error
        })

    except (ValueError, np.linalg.LinAlgError) as e:
        failed.append({
            "particle_id": particle_id,
            "reason": str(e)
        })

# 4. Save results
results = pd.DataFrame(results)

Path("outputs").mkdir(exist_ok=True)

results.to_csv(
    "outputs/momentum_results.csv",
    index=False
)

pd.DataFrame(
    failed, columns=["particle_id", "reason"]
).to_csv("outputs/failed_fits.csv", index=False)

# 5. Display results
print("Successful fits:", len(results))
print("Failed fits:", len(failed))

if not results.empty:
    columns = [
        "n_hits",
        "radius_mm",
        "fit_rmse_mm",
        "pt_true",
        "pt_reco",
        "relative_error_pct"
    ]

    print("\nRECONSTRUCTION RESULTS:")
    print(results[columns].round(4).to_string(index=False))

    print("\nSUMMARY:")
    print("Mean fitting RMSE (mm):",
          round(results["fit_rmse_mm"].mean(), 4))

    print("Momentum MAE (GeV/c):",
          round(results["absolute_error"].mean(), 4))

    print("Mean relative error (%):",
          round(results["relative_error_pct"].mean(), 4))

    print("Median relative error (%):",
          round(results["relative_error_pct"].median(), 4))

print("\nResults saved to outputs/momentum_results.csv")
