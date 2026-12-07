
from astroquery.sdss import SDSS
import pandas as pd
import numpy as np
from pathlib import Path
from io import StringIO
import time

DATA_RELEASE = 19
BATCH_SIZE = 20
REQUEST_DELAY = 15

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = ROOT / "data" / "sdss_dr19_galaxies.csv"
OUTPUT_FILE = ROOT / "data" / "sdss_dr19_galaxies_with_psf.csv"
CACHE_FILE = ROOT / "data" / "psf_cache.csv"

# Load galaxy catalog
df = pd.read_csv(
    INPUT_FILE,
    dtype={"Object_ID": str, "Field_ID": str}
)

field_ids = df["Field_ID"].unique().tolist()

# Load previously collected PSF data
if CACHE_FILE.exists():
    psf_df = pd.read_csv(
        CACHE_FILE,
        dtype={"Field_ID": str}
    )
else:
    psf_df = pd.DataFrame(
        columns=["Field_ID", "PSF_Size"]
    )

completed = set(psf_df["Field_ID"])

remaining = [
    field_id for field_id in field_ids
    if field_id not in completed
]

print("Total galaxies:", len(df))
print("Unique fields:", len(field_ids))
print("Previously collected:", len(completed))
print("Remaining fields:", len(remaining))

# Retrieve missing PSF data
for start in range(0, len(remaining), BATCH_SIZE):

    batch = remaining[start:start + BATCH_SIZE]

    ids = ",".join(
        f"CAST('{field_id}' AS BIGINT)"
        for field_id in batch
    )

    query = f"""
    SELECT
        fieldID AS Field_ID,
        psfWidth_r AS PSF_Size
    FROM Field
    WHERE fieldID IN ({ids})
    """

    print(
        f"Retrieving fields "
        f"{start + 1}-"
        f"{min(start + BATCH_SIZE, len(remaining))}"
        f" / {len(remaining)}"
    )

    try:
        response = SDSS.query_sql_async(
            query,
            data_release=DATA_RELEASE,
            timeout=120,
            cache=False
        )

        response.raise_for_status()

        if response.text.lstrip().startswith("<"):
            raise RuntimeError(
                "SDSS returned an HTML error."
            )

        new_data = pd.read_csv(
            StringIO(response.text),
            comment="#",
            dtype={"Field_ID": str}
        )

        psf_df = pd.concat(
            [psf_df, new_data],
            ignore_index=True
        )

        psf_df = psf_df.drop_duplicates(
            subset="Field_ID"
        )

        # Save progress immediately
        psf_df.to_csv(CACHE_FILE, index=False)

        print("Successfully saved fields:", len(psf_df))

    except Exception as error:
        print("\nRequest failed:", error)
        print("Previous progress has been preserved.")
        print("Run this script again later to resume.")
        break

    if start + BATCH_SIZE < len(remaining):
        print(f"Waiting {REQUEST_DELAY} seconds...")
        time.sleep(REQUEST_DELAY)

# Merge collected PSF information
df = df.merge(
    psf_df,
    on="Field_ID",
    how="left",
    validate="many_to_one"
)

df["PSF_Size"] = pd.to_numeric(
    df["PSF_Size"],
    errors="coerce"
)

df.loc[df["PSF_Size"] <= 0, "PSF_Size"] = np.nan

df["Size_PSF_Ratio"] = (
    df["Angular_Size"] / df["PSF_Size"]
)

df.to_csv(OUTPUT_FILE, index=False)

print("\n===== COLLECTION RESULTS =====")
print("Fields collected:", len(psf_df))
print("Total unique fields:", len(field_ids))
print("Total galaxies:", len(df))
print("Galaxies with PSF:", df["PSF_Size"].notna().sum())
print("Missing PSF:", df["PSF_Size"].isna().sum())

print("\n===== PSF STATISTICS =====")
print(df["PSF_Size"].describe())

print("\nSaved to:", OUTPUT_FILE)
