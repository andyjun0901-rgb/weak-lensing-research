
import galsim
import numpy as np
import pandas as pd
import time
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data" / "sdss_dr19_master_catalog.csv"

OUTPUT = ROOT / "simulation" / "galaxy_models_v2"
OUTPUT.mkdir(parents=True, exist_ok=True)

MANIFEST = OUTPUT / "simulation_manifest.csv"

PIXEL_SCALE = 0.396127
IMAGE_SIZE = 128
SEED = 42

GS_PARAMS = galsim.GSParams(
    folding_threshold=0.01,
    maximum_fft_size=4096
)

# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(
    INPUT,
    dtype={"Object_ID": str}
)

required = [
    "Object_ID",
    "Angular_Size",
    "Axis_Ratio",
    "Position_Angle",
    "PSF_Size",
    "SNR",
    "FracDeV"
]

missing = [
    c for c in required
    if c not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

# ==========================================
# 3. RESUME PREVIOUS PROGRESS
# ==========================================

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

print("Total galaxies:", len(df), flush=True)
print("Already completed:", len(completed), flush=True)
print("Remaining:", len(df) - len(completed), flush=True)

start_time = time.time()

# ==========================================
# 4. GALAXY SIMULATION
# ==========================================

for i, row in df.iterrows():

    obj_id = row["Object_ID"]

    if obj_id in completed:
        continue

    try:

        radius = float(row["Angular_Size"])
        q = float(row["Axis_Ratio"])
        angle = float(row["Position_Angle"]) % 180
        psf_size = float(row["PSF_Size"])
        snr = float(row["SNR"])
        fracdev = float(row["FracDeV"])

        values = [
            radius,
            q,
            angle,
            psf_size,
            snr,
            fracdev
        ]

        if not np.all(np.isfinite(values)):
            raise ValueError("Nonfinite parameters")

        if not (
            radius > 0
            and 0 < q <= 1
            and psf_size > 0
            and snr > 0
            and 0 <= fracdev <= 1
        ):
            raise ValueError("Invalid parameters")

        # ==================================
        # 5. BUILD GALAXY PROFILE
        # ==================================

        components = []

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

        galaxy = galaxy.shear(
            q=q,
            beta=angle * galsim.degrees
        )

        # ==================================
        # 6. ADAPTIVE IMAGE SIZE
        # ==================================

        required_size = int(np.ceil(
            (12 * radius / np.sqrt(q)
             + 6 * psf_size) / PIXEL_SCALE
        ))

        image_size = max(
            IMAGE_SIZE,
            required_size
        )

        # Keep image dimensions even
        image_size += image_size % 2

        if image_size > 1024:
            raise ValueError(
                "Galaxy requires an oversized image"
            )

        # ==================================
        # 7. CLEAN GALAXY IMAGE
        # ==================================

        clean = galaxy.drawImage(
            nx=image_size,
            ny=image_size,
            scale=PIXEL_SCALE,
            method="real_space"
        )

        # ==================================
        # 8. PSF CONVOLUTION
        # ==================================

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
            method="fft"
        )

        psf_image = psf.drawImage(
            nx=image_size,
            ny=image_size,
            scale=PIXEL_SCALE
        )

        # ==================================
        # 9. ADD GAUSSIAN NOISE
        # ==================================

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

        rng = galsim.BaseDeviate(SEED + i)

        noisy.addNoise(
            galsim.GaussianNoise(
                rng,
                sigma=noise_sigma
            )
        )

        # ==================================
        # 10. SAVE ARRAYS
        # ==================================

        np.savez_compressed(
            OUTPUT / f"{obj_id}.npz",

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

        records[obj_id] = {
            "Object_ID": obj_id,
            "Status": "Success",
            "Noise_Sigma": noise_sigma,
            "Image_Size": image_size,
            "Error": ""
        }

    except Exception as e:

        records[obj_id] = {
            "Object_ID": obj_id,
            "Status": "Failed",
            "Noise_Sigma": np.nan,
            "Image_Size": np.nan,
            "Error": str(e)
        }

        print(
            f"Failed: {obj_id} | {e}",
            flush=True
        )

    # Save progress after every galaxy

    pd.DataFrame(
        records.values()
    ).to_csv(MANIFEST, index=False)

    if (i + 1) % 10 == 0:

        elapsed = time.time() - start_time

        success = sum(
            r["Status"] == "Success"
            for r in records.values()
        )

        failed = sum(
            r["Status"] == "Failed"
            for r in records.values()
        )

        print(
            f"Processed {i+1}/{len(df)}"
            f" | Success: {success}"
            f" | Failed: {failed}"
            f" | Elapsed: {elapsed/60:.1f} min",
            flush=True
        )

# ==========================================
# 11. FINAL RESULTS
# ==========================================

manifest = pd.DataFrame(records.values())

manifest.to_csv(
    MANIFEST,
    index=False
)

print("\n========== FINAL RESULTS ==========")

print("Total galaxies:", len(df))

print(
    "Successful:",
    (manifest["Status"] == "Success").sum()
)

print(
    "Failed:",
    (manifest["Status"] == "Failed").sum()
)

print(
    "Total time:",
    round((time.time() - start_time) / 60, 2),
    "minutes"
)

print("Saved to:", OUTPUT)
print("GALSIM SIMULATION FINISHED")
