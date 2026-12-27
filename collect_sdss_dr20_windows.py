
import requests
import csv
import math
import time

from pathlib import Path
from io import StringIO


# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = ROOT / "data_collection" / "data" / "raw"
PROCESSED_DIR = ROOT / "data_collection" / "data" / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

TARGET = 1000

URL = (
    "https://skyserver.sdss.org/dr20/"
    "SkyServerWS/SearchTools/SqlSearch"
)

print("SDSS DR20 COLLECTION STARTED", flush=True)


# ==========================================
# SQL QUERY
# ==========================================

sql = f"""
SELECT TOP {TARGET}

    s.objID,
    s.ra,
    s.dec,
    s.z,
    s.zErr,

    p.expAB_r,
    p.petroMag_r,
    p.petroMagErr_r,
    p.petroFlux_r,
    p.petroFluxIvar_r,
    p.petroR50_r,
    p.petroR90_r,
    p.fracDeV_r,
    p.psffwhm_r

FROM SpecPhoto AS s

JOIN PhotoObj AS p
    ON s.objID = p.objID

WHERE
    s.zWarning = 0
    AND s.z > 0
    AND s.z < 1

    AND p.type = 3
    AND p.clean = 1

    AND p.expAB_r > 0
    AND p.expAB_r <= 1

    AND p.petroMagErr_r > 0
    AND p.petroFluxIvar_r > 0

    AND p.petroR50_r > 0
    AND p.petroR90_r > 0
    AND p.psffwhm_r > 0
"""


# ==========================================
# DOWNLOAD
# ==========================================

session = requests.Session()

response = None

for attempt in range(1, 6):

    try:
        print(
            f"Connecting... attempt {attempt}/5",
            flush=True
        )

        response = session.get(
            URL,
            params={
                "cmd": sql,
                "format": "csv"
            },
            timeout=(30, 180)
        )

        response.raise_for_status()

        if response.text.lstrip().startswith("{"):
            raise RuntimeError(response.text[:1000])

        print("Download successful!", flush=True)
        break

    except requests.exceptions.RequestException as error:

        print("Connection error:", error, flush=True)

        if attempt == 5:
            raise

        time.sleep(attempt * 10)


# ==========================================
# PARSE CSV
# ==========================================

lines = [
    line for line in response.text.splitlines()
    if line.strip() and not line.startswith("#")
]

reader = csv.DictReader(StringIO("\n".join(lines)))

rows = list(reader)

print("Downloaded rows:", len(rows), flush=True)


# ==========================================
# FEATURE ENGINEERING
# ==========================================

feature_columns = [
    "objID",
    "ra",
    "dec",
    "SNR",
    "Ellipticity",
    "Redshift",
    "Redshift_Error",
    "Angular_Size",
    "Magnitude_r",
    "PSF_Size",
    "Size_PSF_Ratio",
    "FracDeV",
    "Concentration"
]

features = []
seen = set()

for row in rows:

    try:

        obj_id = row["objID"]

        if obj_id in seen:
            continue

        seen.add(obj_id)

        exp_ab = float(row["expAB_r"])
        flux = float(row["petroFlux_r"])
        ivar = float(row["petroFluxIvar_r"])

        r50 = float(row["petroR50_r"])
        r90 = float(row["petroR90_r"])

        psf = float(row["psffwhm_r"])

        if min(exp_ab, ivar, r50, r90, psf) <= 0:
            continue

        if exp_ab > 1:
            continue

        snr = flux * math.sqrt(ivar)

        feature = {
            "objID": obj_id,
            "ra": row["ra"],
            "dec": row["dec"],
            "SNR": snr,
            "Ellipticity": 1 - exp_ab,
            "Redshift": row["z"],
            "Redshift_Error": row["zErr"],
            "Angular_Size": r50,
            "Magnitude_r": row["petroMag_r"],
            "PSF_Size": psf,
            "Size_PSF_Ratio": r50 / psf,
            "FracDeV": row["fracDeV_r"],
            "Concentration": r90 / r50
        }

        features.append(feature)

    except (ValueError, TypeError, KeyError):
        continue


# ==========================================
# SAVE RAW DATA
# ==========================================

raw_path = RAW_DIR / "sdss_dr20_raw_1000.csv"

with open(raw_path, "w", newline="", encoding="utf-8") as file:

    writer = csv.DictWriter(
        file,
        fieldnames=rows[0].keys()
    )

    writer.writeheader()
    writer.writerows(rows)


# ==========================================
# SAVE FEATURES
# ==========================================

feature_path = (
    PROCESSED_DIR / "sdss_dr20_features_1000.csv"
)

with open(
    feature_path,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=feature_columns
    )

    writer.writeheader()
    writer.writerows(features)


# ==========================================
# SUMMARY
# ==========================================

print("\n========== FINAL RESULTS ==========")

print("Downloaded:", len(rows))
print("Valid feature rows:", len(features))
print("Unique galaxies:", len(seen))

print("\nRaw CSV:", raw_path)
print("Feature CSV:", feature_path)

print("\nDATA COLLECTION COMPLETED!")
