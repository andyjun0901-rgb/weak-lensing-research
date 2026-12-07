
import pandas as pd
import requests
from pathlib import Path
import time

# ==========================================
# 1. PATHS AND SETTINGS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "sdss_dr19_galaxies_complete.csv"
IMAGE_DIR = ROOT / "data" / "galaxy_images"
MANIFEST_FILE = IMAGE_DIR / "image_manifest.csv"

IMAGE_DIR.mkdir(parents=True, exist_ok=True)

BASE_URL = (
    "https://skyserver.sdss.org/dr19/"
    "SkyServerWS/ImgCutout/getjpeg"
)

IMAGE_SIZE = 256
SCALE = 0.396127

MAX_RETRIES = 3
DELAY = 0.3


# ==========================================
# 2. LOAD GALAXY DATA
# ==========================================

df = pd.read_csv(
    INPUT_FILE,
    dtype={"Object_ID": str}
)

required_columns = ["Object_ID", "RA", "DEC"]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

print("Total galaxies:", len(df))


# ==========================================
# 3. LOAD EXISTING DOWNLOAD RECORDS
# ==========================================

if MANIFEST_FILE.exists():
    manifest = pd.read_csv(
        MANIFEST_FILE,
        dtype={"Object_ID": str}
    )

    completed = set(
        manifest.loc[
            manifest["Status"] == "success",
            "Object_ID"
        ]
    )
else:
    manifest = pd.DataFrame(
        columns=[
            "Object_ID",
            "RA",
            "DEC",
            "Filename",
            "Status"
        ]
    )

    completed = set()


# ==========================================
# 4. DOWNLOAD IMAGES
# ==========================================

session = requests.Session()

for index, row in df.iterrows():

    object_id = str(row["Object_ID"])
    ra = row["RA"]
    dec = row["DEC"]

    image_path = IMAGE_DIR / f"{object_id}.jpg"

    # Skip existing successful images
    if object_id in completed and image_path.exists():
        continue

    if pd.isna(ra) or pd.isna(dec):
        status = "missing_coordinates"

    else:

        params = {
            "ra": float(ra),
            "dec": float(dec),
            "scale": SCALE,
            "width": IMAGE_SIZE,
            "height": IMAGE_SIZE,
            "opt": ""
        }

        status = "failed"

        for attempt in range(1, MAX_RETRIES + 1):

            try:

                response = session.get(
                    BASE_URL,
                    params=params,
                    timeout=30
                )

                response.raise_for_status()

                # Verify that the response is JPEG data
                if not response.content.startswith(b"\xff\xd8\xff"):
                    raise ValueError(
                        "Response is not a valid JPEG image."
                    )

                image_path.write_bytes(response.content)

                status = "success"
                break

            except Exception as error:

                print(
                    f"Failed {object_id}, "
                    f"attempt {attempt}: {error}"
                )

                time.sleep(attempt * 2)

        time.sleep(DELAY)

    # Update manifest
    new_record = {
        "Object_ID": object_id,
        "RA": ra,
        "DEC": dec,
        "Filename": image_path.name,
        "Status": status
    }

    manifest = pd.concat(
        [manifest, pd.DataFrame([new_record])],
        ignore_index=True
    )

    # Save progress after every galaxy
    manifest.to_csv(
        MANIFEST_FILE,
        index=False
    )

    if (index + 1) % 25 == 0:
        successful = (manifest["Status"] == "success").sum()

        print(
            f"Progress: {index + 1}/{len(df)} | "
            f"Successful: {successful}"
        )


# ==========================================
# 5. FINAL SUMMARY
# ==========================================

success_count = (
    manifest["Status"] == "success"
).sum()

failed_count = (
    manifest["Status"] == "failed"
).sum()

missing_count = (
    manifest["Status"] == "missing_coordinates"
).sum()

print("\n========== IMAGE COLLECTION COMPLETE ==========")

print("Total galaxies:", len(df))
print("Successful images:", success_count)
print("Failed images:", failed_count)
print("Missing coordinates:", missing_count)

print("Image folder:", IMAGE_DIR)
print("Manifest:", MANIFEST_FILE)

session.close()
