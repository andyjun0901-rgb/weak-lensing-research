
import galsim
import numpy as np
import pandas as pd
import time
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "simulation" / "galaxy_models_v2"

OUTPUT = ROOT / "simulation" / "uncertainty"
OUTPUT.mkdir(parents=True, exist_ok=True)

RESULT_FILE = OUTPUT / "measurement_uncertainty.csv"

N_TRIALS = 100
MIN_VALID = 80
SEED = 2027

# ==========================================
# 2. LOAD SIMULATION MANIFEST
# ==========================================

manifest = pd.read_csv(
    INPUT / "simulation_manifest.csv",
    dtype={"Object_ID": str}
)

files = [
    INPUT / f"{obj_id}.npz"
    for obj_id in manifest.loc[
        manifest["Status"] == "Success",
        "Object_ID"
    ]
]

if not files:
    raise RuntimeError("No successful simulations found.")

# ==========================================
# 3. RESUME PREVIOUS PROGRESS
# ==========================================

records = {}

if RESULT_FILE.exists():

    previous = pd.read_csv(
        RESULT_FILE,
        dtype={"Object_ID": str}
    )

    for record in previous.to_dict("records"):
        records[record["Object_ID"]] = record

completed = set(records)

print("Total galaxies:", len(files), flush=True)
print("Trials per galaxy:", N_TRIALS, flush=True)
print("Already processed:", len(completed), flush=True)

start_time = time.time()

# ==========================================
# 4. SHAPE MEASUREMENT FUNCTION
# ==========================================

def measure_shape(image, psf):

    result = galsim.hsm.EstimateShear(
        image,
        psf,
        shear_est="REGAUSS",
        strict=False
    )

    if result.correction_status != 0:
        raise ValueError("Shape correction failed")

    e1 = float(result.corrected_e1)
    e2 = float(result.corrected_e2)

    if not np.all(np.isfinite([e1, e2])):
        raise ValueError("Invalid ellipticity")

    if np.hypot(e1, e2) >= 1:
        raise ValueError("Unphysical ellipticity")

    return e1, e2

# ==========================================
# 5. REPEATED NOISE SIMULATION
# ==========================================

for i, file in enumerate(files):

    obj_id = file.stem

    if obj_id in completed:
        continue

    record = {
        "Object_ID": obj_id,
        "Total_Trials": N_TRIALS,
        "Valid_Trials": 0,
        "Failed_Trials": N_TRIALS,
        "Status": "Failed"
    }

    try:

        with np.load(file) as data:

            convolved = data["convolved"].copy()
            psf_array = data["psf"].copy()

            noise_sigma = float(data["noise_sigma"])
            pixel_scale = float(data["pixel_scale"])

            q = float(data["axis_ratio"])
            angle = float(data["position_angle"])

        base_image = galsim.Image(
            convolved,
            scale=pixel_scale
        )

        psf_image = galsim.Image(
            psf_array,
            scale=pixel_scale
        )

        # Model intrinsic distortion

        e_true = (1 - q**2) / (1 + q**2)
        theta = np.deg2rad(angle)

        true_e1 = e_true * np.cos(2 * theta)
        true_e2 = e_true * np.sin(2 * theta)

        record["True_e1"] = true_e1
        record["True_e2"] = true_e2

        # Noise-free shape measurement

        try:

            ref_e1, ref_e2 = measure_shape(
                base_image,
                psf_image
            )

        except Exception:

            ref_e1 = np.nan
            ref_e2 = np.nan

        record["Reference_e1"] = ref_e1
        record["Reference_e2"] = ref_e2

        e1_values = []
        e2_values = []

        # Repeat measurement with independent noise

        for trial in range(N_TRIALS):

            image = base_image.copy()

            seed = SEED + i * N_TRIALS + trial

            rng = galsim.BaseDeviate(seed)

            image.addNoise(
                galsim.GaussianNoise(
                    rng,
                    sigma=noise_sigma
                )
            )

            try:

                e1, e2 = measure_shape(
                    image,
                    psf_image
                )

                e1_values.append(e1)
                e2_values.append(e2)

            except Exception:

                continue

        valid = len(e1_values)
        failed = N_TRIALS - valid

        record["Valid_Trials"] = valid
        record["Failed_Trials"] = failed
        record["Success_Rate"] = valid / N_TRIALS

        # ==================================
        # 6. CALCULATE UNCERTAINTY
        # ==================================

        if valid >= 2:

            e1_values = np.array(e1_values)
            e2_values = np.array(e2_values)

            mean_e1 = np.mean(e1_values)
            mean_e2 = np.mean(e2_values)

            sigma_e1 = np.std(e1_values, ddof=1)
            sigma_e2 = np.std(e2_values, ddof=1)

            sigma_meas = np.sqrt(
                (sigma_e1**2 + sigma_e2**2) / 2
            )

            covariance = np.cov(
                e1_values,
                e2_values,
                ddof=1
            )[0, 1]

            record.update({

                "Mean_e1": mean_e1,
                "Mean_e2": mean_e2,

                "Sigma_e1": sigma_e1,
                "Sigma_e2": sigma_e2,

                "Measurement_Uncertainty": sigma_meas,

                "Covariance_e1_e2": covariance,

                "Bias_e1": mean_e1 - true_e1,
                "Bias_e2": mean_e2 - true_e2,

                "Noise_Bias_e1": mean_e1 - ref_e1,
                "Noise_Bias_e2": mean_e2 - ref_e2,

                "RMSE_e1": np.sqrt(
                    np.mean((e1_values - true_e1)**2)
                ),

                "RMSE_e2": np.sqrt(
                    np.mean((e2_values - true_e2)**2)
                ),

                "Status": (
                    "Success"
                    if valid >= MIN_VALID
                    else "Low_Validity"
                )
            })

        else:

            record["Status"] = "Insufficient_Measurements"

    except Exception as error:

        record["Error"] = str(error)

        print(
            f"Failed: {obj_id} | {error}",
            flush=True
        )

    # ======================================
    # 7. SAVE CHECKPOINT
    # ======================================

    records[obj_id] = record

    pd.DataFrame(
        records.values()
    ).to_csv(RESULT_FILE, index=False)

    if (i + 1) % 10 == 0:

        elapsed = (time.time() - start_time) / 60

        success = sum(
            r["Status"] == "Success"
            for r in records.values()
        )

        print(
            f"Processed {i+1}/{len(files)}"
            f" | Success: {success}"
            f" | Elapsed: {elapsed:.1f} min",
            flush=True
        )

# ==========================================
# 8. FINAL RESULTS
# ==========================================

results = pd.DataFrame(records.values())

results.to_csv(
    RESULT_FILE,
    index=False
)

print("\n========== FINAL RESULTS ==========")

print(results["Status"].value_counts())

print("\nTotal valid measurements:")
print(results["Valid_Trials"].sum())

if "Measurement_Uncertainty" in results.columns:

    valid_results = results[
        results["Status"] == "Success"
    ]

    print("\nMeasurement uncertainty statistics:")

    print(
        valid_results[
            [
                "Sigma_e1",
                "Sigma_e2",
                "Measurement_Uncertainty"
            ]
        ].describe()
    )

print("\nSaved:", RESULT_FILE)

print(
    "Total time:",
    round((time.time() - start_time) / 60, 2),
    "minutes"
)

print("MEASUREMENT UNCERTAINTY FINISHED")
