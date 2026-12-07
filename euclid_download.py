
import time
import pandas as pd
from pathlib import Path

from astroquery.ipac.irsa import Irsa
from astropy.utils.data import conf

# ==========================================
# CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data" / "euclid"
OUT.mkdir(parents=True, exist_ok=True)

OUTPUT = OUT / "euclid_dr1_galaxies.csv"

conf.remote_timeout = 300
Irsa.TIMEOUT = 300

MER = "euclid_dr1_mer_catalogue_deep_survey"
PHZ = "euclid_dr1_phz_photo_z_deep_survey"

# Official Euclid Deep Field North example region
RA = 269.46
DEC = 66.0
SIZE = 0.0833333333  # 5 arcminutes in degrees

# ==========================================
# OFFICIAL DR1 QUERY
# ==========================================

query = f"""
SELECT
    mer.object_id,
    mer.ra,
    mer.dec,

    phz.phz_median,
    phz.phz_90_int_1,
    phz.phz_90_int_2,
    phz.phz_classification,
    phz.phz_flags,

    phz.flux_vis_unif,
    phz.flux_y_unif,
    phz.flux_j_unif,
    phz.flux_h_unif

FROM {MER} AS mer

JOIN {PHZ} AS phz
    ON mer.object_id = phz.object_id

WHERE
    CONTAINS(
        POINT('ICRS', mer.ra, mer.dec),
        BOX(
            'ICRS',
            {RA},
            {DEC},
            {SIZE},
            {SIZE}
        )
    ) = 1

    AND phz.flux_vis_unif > 0
    AND phz.flux_y_unif > 0
    AND phz.flux_j_unif > 0
    AND phz.flux_h_unif > 0

    AND phz.phz_classification = 2
    AND phz.phz_flags = 0
"""

# ==========================================
# EXECUTE WITH RETRIES
# ==========================================

print("Euclid DR1 Deep Survey", flush=True)
print("Submitting official catalog query...", flush=True)

for attempt in range(1, 4):

    try:

        print(
            f"Attempt {attempt}/3",
            flush=True
        )

        result = Irsa.query_tap(
            query,
            async_job=True
        )

        print("Query completed. Processing results...", flush=True)

        df = result.to_table().to_pandas()

        if df.empty:
            raise RuntimeError("No galaxies returned.")

        df["object_id"] = (
            df["object_id"].astype(str)
        )

        df = df.drop_duplicates(
            subset="object_id"
        )

        # ==================================
        # DERIVED PARAMETERS
        # ==================================

        df["Redshift_90_Interval_Width"] = (
            df["phz_90_int_2"] -
            df["phz_90_int_1"]
        )

        df["Survey"] = "Euclid_DR1_Deep"

        # ==================================
        # SAVE
        # ==================================

        df.to_csv(
            OUTPUT,
            index=False
        )

        summary = pd.DataFrame({
            "Parameter": df.columns,
            "Valid": df.notna().sum().values,
            "Missing": df.isna().sum().values,
            "Coverage_Percent": (
                df.notna().mean().values * 100
            ).round(2)
        })

        summary.to_csv(
            OUT / "euclid_summary.csv",
            index=False
        )

        print("\n========== SUCCESS ==========")
        print("Galaxies:", len(df))
        print("Unique IDs:", df["object_id"].nunique())
        print("Columns:", len(df.columns))
        print("\n", summary.to_string(index=False))
        print("\nSaved:", OUTPUT)

        break

    except Exception as error:

        print(
            f"\nAttempt {attempt} failed: {error}",
            flush=True
        )

        if attempt == 3:
            print("\nAll attempts failed.")
            raise

        print("Waiting 30 seconds before retry...", flush=True)
        time.sleep(30)

print("\nEUCLID DOWNLOAD FINISHED", flush=True)
