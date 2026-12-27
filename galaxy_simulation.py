
import galsim
import numpy as np
import pandas as pd
import time
from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = (
    ROOT / "data_collection" / "data" /
    "processed" / "sdss_dr20_galsim_input.csv"
)

# Separate output: never overwrite old simulations
OUTPUT = ROOT / "simulation" / "galaxy_models_dr20_100k"
OUTPUT.mkdir(parents=True, exist_ok=True)

MANIFEST = OUTPUT / "simulation_manifest.csv"

PIXEL_SCALE = 0.396127
IMAGE_SIZE = 128
MAX_IMAGE_SIZE = 1024

SEED = 2027

GS_PARAMS = galsim.GSParams(
    folding_threshold=0.01,
    maximum_fft_size=4096
)

CHECKPOINT_INTERVAL = 100

# ==================================================
# 2. LOAD DATA
# ==================================================

print("=" * 55, flush=True)
print("SDSS DR20 GALAXY SIMULATION", flush=True)
print("=" * 55, flush=True)

print("Loading catalog...", flush=True)

df = pd.read_csv(
    INPUT,
    dtype={"Object_ID": str}
)

print("Catalog rows:", len(df), flush=True)

required = [
    "Object_ID",
    "Axis_Ratio",
    "Position_Angle",
    "SNR",
    "Angular_Size",
    "PSF_Size",
    "FracDeV"
]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df["Object_ID"].isna().any():
    raise ValueError("Missing Object_ID values")

if df["Object_ID"].duplicated().any():
    raise ValueError("Duplicate Object_ID values")

# ==================================================
# 3. RESUME PREVIOUS PROGRESS
# ==================================================

records = {}

if MANIFEST.exists():

    previous = pd.read_csv(
        MANIFEST,
        dtype={"Object_ID": str}
    )

    for record in previous.to_dict("records"):
        records[record["Object_ID"]] = record

completed = {
    obj_id
    for obj_id, record in records.items()
    if record["Status"] == "Success"
    and (OUTPUT / f"{obj_id}.npz").exists()
}

print("Previously completed:", len(completed), flush=True)

# ==================================================
# 4. GALAXY SIMULATION
# ==================================================

start_time = time.time()

for i, row in df.iterrows():

    obj_id = row["Object_ID"]

    # Resume successful simulations
    if obj_id in completed:
        continue

    output_file = OUTPUT / f"{obj_id}.npz"

    record = {
        "Object_ID": obj_id,
        "Status": "Failed",
        "Image_Size": np.nan,
        "Noise_Sigma": np.nan,
        "Error": ""
    }

    try:

        # ------------------------------------------
        # LOAD PARAMETERS
        # ------------------------------------------

        radius = float(row["Angular_Size"])
        q = float(row["Axis_Ratio"])
        angle = float(row["Position_Angle"])
        psf_size = float(row["PSF_Size"])
        snr = float(row["SNR"])
        fracdev = float(row["FracDeV"])

        values = [
            radius, q, angle,
            psf_size, snr, fracdev
        ]

        if not np.all(np.isfinite(values)):
            raise ValueError("Nonfinite parameters")

        # ------------------------------------------
        # VALIDATION
        # ------------------------------------------

        if not (radius > 0):
            raise ValueError("Invalid galaxy size")

        if not (0 < q <= 1):
            raise ValueError("Invalid axis ratio")

        if not (0 <= angle < 180):
            raise ValueError("Invalid position angle")

        if not (psf_size > 0):
            raise ValueError("Invalid PSF size")

        if not (snr > 0):
            raise ValueError("Invalid SNR")

        if not (0 <= fracdev <= 1):
            raise ValueError("Invalid FracDeV")

        # ------------------------------------------
        # BUILD DISK + BULGE
        # ------------------------------------------

        components = []

        # Simplified model:
        # Both components use the measured galaxy
        # half-light radius because separate component
        # radii are unavailable in this catalog.

        if fracdev < 1:

            disk = galsim.Sersic(
                n=1,
                half_light_radius=radius,
                trunc=8 * radius,
                flux=1 - fracdev,
                gsparams=GS_PARAMS
            )

            components.append(disk)

        if fracdev > 0:

            bulge = galsim.Sersic(
                n=4,
                half_light_radius=radius,
                trunc=8 * radius,
                flux=fracdev,
                gsparams=GS_PARAMS
            )

            components.append(bulge)

        if len(components) == 1:
            galaxy = components[0]

        else:
            galaxy = galsim.Add(components)

        # Apply observed axis ratio and position angle
        galaxy = galaxy.shear(
            q=q,
            beta=angle * galsim.degrees
        )

        # ------------------------------------------
        # ADAPTIVE IMAGE SIZE
        # ------------------------------------------

        required_size = int(np.ceil(
            (
                12 * radius / np.sqrt(q)
                + 6 * psf_size
            ) / PIXEL_SCALE
        ))

        image_size = max(
            IMAGE_SIZE,
            required_size
        )

        image_size += image_size % 2

        if image_size > MAX_IMAGE_SIZE:
            raise ValueError(
                f"Image too large: {image_size}"
            )

        # ------------------------------------------
        # CLEAN IMAGE
        # ------------------------------------------

        clean = galaxy.drawImage(
            nx=image_size,
            ny=image_size,
            scale=PIXEL_SCALE,
            method="auto"
        )

        # ------------------------------------------
        # PSF CONVOLUTION
        # ------------------------------------------

        psf = galsim.Gaussian(
            fwhm=psf_size,
            gsparams=GS_PARAMS
        )

        observed = galsim.Convolve(
            [galaxy, psf],
            gsparams=GS_PARAMS
        )

        convolved = observed.drawImage(
            nx=image_size,
            ny=image_size,
            scale=PIXEL_SCALE,
            method="auto"
        )

        psf_image = psf.drawImage(
            nx=image_size,
            ny=image_size,
            scale=PIXEL_SCALE
        )

        # ------------------------------------------
        # GAUSSIAN NOISE
        # ------------------------------------------

        noise_sigma = (
            np.sqrt(
                np.sum(convolved.array ** 2)
            ) / snr
        )

        if not np.isfinite(noise_sigma):
            raise ValueError("Invalid noise sigma")

        if noise_sigma <= 0:
            raise ValueError("Nonpositive noise sigma")

        noisy = convolved.copy()

        # Deterministic seed for reproducibility
        rng = galsim.BaseDeviate(SEED + i)

        noisy.addNoise(
            galsim.GaussianNoise(
                rng,
                sigma=noise_sigma
            )
        )

        # ------------------------------------------
        # SAVE SIMULATION
        # ------------------------------------------

        np.savez_compressed(
            output_file,

            clean=clean.array,
            convolved=convolved.array,
            noisy=noisy.array,
            psf=psf_image.array,

            noise_sigma=noise_sigma,
            pixel_scale=PIXEL_SCALE,
            image_size=image_size,

            axis_ratio=q,
            position_angle=angle,
            angular_size=radius,
            psf_size=psf_size,
            snr=snr,
            fracdev=fracdev,

            random_seed=SEED + i
        )

        record.update({
            "Status": "Success",
            "Image_Size": image_size,
            "Noise_Sigma": noise_sigma
        })

    except Exception as error:

        record["Status"] = "Failed"
        record["Error"] = str(error)

    # ----------------------------------------------
    # SAVE RECORD
    # ----------------------------------------------

    records[obj_id] = record

    # Checkpoint every 100 rows
    if (i + 1) % CHECKPOINT_INTERVAL == 0:

        pd.DataFrame(
            records.values()
        ).to_csv(
            MANIFEST,
            index=False
        )

        success = sum(
            r["Status"] == "Success"
            for r in records.values()
        )

        failed = sum(
            r["Status"] == "Failed"
            for r in records.values()
        )

        skipped = sum(
            r["Status"] == "Skipped_Missing_PA"
            for r in records.values()
        )

        elapsed = (time.time() - start_time) / 60

        print(
            f"Processed {i+1}/{len(df)}"
            f" | Success: {success}"
            f" | Failed: {failed}"
            f" | Elapsed: {elapsed:.1f} min",
            flush=True
        )

# ==================================================
# 5. FINAL MANIFEST
# ==================================================

manifest = pd.DataFrame(
    records.values()
)

manifest.to_csv(
    MANIFEST,
    index=False
)

print("\n" + "=" * 55)
print("FINAL RESULTS")
print("=" * 55)

print("Catalog galaxies:", len(df))
print("Position angles available:",
      df["Position_Angle"].notna().sum())

print("\nSimulation status:")
print(manifest["Status"].value_counts())

print("\nSuccessful image files:",
      len(list(OUTPUT.glob("*.npz"))))

print("\nOutput folder:", OUTPUT)

print(
    "\nTotal elapsed time:",
    round((time.time() - start_time) / 60, 2),
    "minutes"
)

print("\nGALAXY SIMULATION FINISHED")
