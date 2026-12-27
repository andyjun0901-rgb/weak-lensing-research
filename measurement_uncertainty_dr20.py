
import galsim
import numpy as np
import pandas as pd
import time

from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_DIR = (
    ROOT / "simulation" / "galaxy_models_dr20_100k"
)

OUTPUT_DIR = (
    ROOT / "simulation" / "uncertainty_dr20_100k"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

RESULT_FILE = (
    OUTPUT_DIR / "measurement_uncertainty.csv"
)

N_TRIALS = 100
MIN_VALID = 80
SEED = 2027
CHECKPOINT_INTERVAL = 10

# ==================================================
# 2. LOAD MANIFEST
# ==================================================

print("=" * 55, flush=True)
print("DR20 MEASUREMENT UNCERTAINTY")
print("=" * 55, flush=True)

manifest_path = INPUT_DIR / "simulation_manifest.csv"

if not manifest_path.exists():
    raise FileNotFoundError(
        f"Simulation manifest not found: {manifest_path}"
    )

manifest = pd.read_csv(
    manifest_path,
    dtype={"Object_ID": str}
)

successful = manifest[
    manifest["Status"] == "Success"
].copy()

files = [
    INPUT_DIR / f"{obj_id}.npz"
    for obj_id in successful["Object_ID"]
]

files = [f for f in files if f.exists()]

if not files:
    raise RuntimeError("No successful simulation files found.")

print("Available galaxies:", len(files), flush=True)
print("Trials per galaxy:", N_TRIALS, flush=True)

# ==================================================
# 3. RESUME PREVIOUS RESULTS
# ==================================================

records = {}

if RESULT_FILE.exists():

    previous = pd.read_csv(
        RESULT_FILE,
        dtype={"Object_ID": str}
    )

    for record in previous.to_dict("records"):
        records[record["Object_ID"]] = record

completed = {
    obj_id
    for obj_id, record in records.items()
    if record["Status"] == "Success"
}

print("Already completed:", len(completed), flush=True)

# ==================================================
# 4. SHAPE MEASUREMENT
# ==================================================

def measure_shape(image, psf):

    result = galsim.hsm.EstimateShear(
        image,
        psf,
        shear_est="REGAUSS",
        strict=False
    )

    if result.correction_status != 0:
        raise ValueError("HSM correction failed")

    e1 = float(result.corrected_e1)
    e2 = float(result.corrected_e2)

    if not np.all(np.isfinite([e1, e2])):
        raise ValueError("Nonfinite ellipticity")

    if np.hypot(e1, e2) >= 1:
        raise ValueError("Unphysical ellipticity")

    return e1, e2

# ==================================================
# 5. PROCESS GALAXIES
# ==================================================

start_time = time.time()

for i, file in enumerate(files):

    obj_id = file.stem

    if obj_id in completed:
        continue

    record = {
        "Object_ID": obj_id,
        "Total_Trials": N_TRIALS,
        "Valid_Trials": 0,
        "Failed_Trials": N_TRIALS,
        "Success_Rate": 0.0,
        "Status": "Failed"
    }

    try:

        with np.load(file) as data:

            convolved = data["convolved"].copy()
            psf_array = data["psf"].copy()

            noise_sigma = float(data["noise_sigma"])
            pixel_scale = float(data["pixel_scale"])

        if not np.all(np.isfinite(convolved)):
            raise ValueError("Invalid galaxy image")

        if not np.all(np.isfinite(psf_array)):
            raise ValueError("Invalid PSF image")

        if noise_sigma <= 0 or pixel_scale <= 0:
            raise ValueError("Invalid noise or pixel scale")

        base_image = galsim.Image(
            convolved,
            scale=pixel_scale
        )

        psf_image = galsim.Image(
            psf_array,
            scale=pixel_scale
        )

        # ------------------------------------------
        # REPEATED INDEPENDENT NOISE
        # ------------------------------------------

        e1_values = []
        e2_values = []

        for trial in range(N_TRIALS):

            image = base_image.copy()

            rng = galsim.BaseDeviate(
                SEED + i * N_TRIALS + trial
            )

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

        # ------------------------------------------
        # CALCULATE UNCERTAINTY
        # ------------------------------------------

        valid = len(e1_values)
        failed = N_TRIALS - valid

        record["Valid_Trials"] = valid
        record["Failed_Trials"] = failed
        record["Success_Rate"] = valid / N_TRIALS

        if valid >= MIN_VALID:

            e1_values = np.asarray(e1_values)
            e2_values = np.asarray(e2_values)

            mean_e1 = np.mean(e1_values)
            mean_e2 = np.mean(e2_values)

            sigma_e1 = np.std(
                e1_values,
                ddof=1
            )

            sigma_e2 = np.std(
                e2_values,
                ddof=1
            )

            uncertainty = np.sqrt(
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

                "Covariance_e1_e2": covariance,

                "Measurement_Uncertainty": uncertainty,

                "Status": "Success"
            })

        else:

            record["Status"] = "Low_Validity"

    except Exception as error:

        record["Error"] = str(error)

        print(
            f"Failed: {obj_id} | {error}",
            flush=True
        )

    records[obj_id] = record

    # ----------------------------------------------
    # CHECKPOINT
    # ----------------------------------------------

    if (i + 1) % CHECKPOINT_INTERVAL == 0:

        pd.DataFrame(
            records.values()
        ).to_csv(
            RESULT_FILE,
            index=False
        )

        success = sum(
            r["Status"] == "Success"
            for r in records.values()
        )

        elapsed = (
            time.time() - start_time
        ) / 60

        print(
            f"Processed {i+1}/{len(files)}"
            f" | Success: {success}"
            f" | Elapsed: {elapsed:.1f} min",
            flush=True
        )

# ==================================================
# 6. FINAL SAVE
# ==================================================

results = pd.DataFrame(
    records.values()
)

results.to_csv(
    RESULT_FILE,
    index=False
)

print("\n" + "=" * 55)
print("FINAL RESULTS")
print("=" * 55)

print(results["Status"].value_counts())

if "Measurement_Uncertainty" in results.columns:

    valid_results = results[
        results["Status"] == "Success"
    ]

    print("\nUncertainty statistics:")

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
    "Elapsed time:",
    round((time.time() - start_time) / 60, 2),
    "minutes"
)

print("\nDR20 UNCERTAINTY CALCULATION FINISHED")
