
import pandas as pd
from astroquery.ipac.irsa import Irsa
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "euclid"

DATA_DIR.mkdir(parents=True, exist_ok=True)

TABLES = {
    "mer": "euclid_dr1_mer_catalogue_wide_survey",
    "photo_z": "euclid_dr1_phz_photo_z_wide",
    "classification": "euclid_dr1_phz_classification_wide",
    "spectro_z": "euclid_dr1_spectro_z_spe_galaxy_candidates_wide_survey"
}

Irsa.TIMEOUT = 180

for name, table in TABLES.items():

    print(f"\n========== {name.upper()} ==========")

    query = f"""
    SELECT
        table_name,
        column_name,
        datatype,
        unit,
        description
    FROM TAP_SCHEMA.columns
    WHERE table_name = '{table}'
       OR table_name LIKE '%.{table}'
    """

    try:

        result = Irsa.query_tap(query).to_table()
        df = result.to_pandas()

        if df.empty:
            print("Table metadata not found.")
            continue

        output = DATA_DIR / f"{name}_columns.csv"

        df.to_csv(output, index=False)

        print("Available columns:", len(df))
        print("Saved to:", output)

        keywords = [
            "object", "ra", "dec", "flux",
            "mag", "radius", "size", "axis",
            "ellip", "shape", "psf", "sersic",
            "redshift", "class", "angle",
            "flag", "prob", "mass", "metal"
        ]

        selected = df[
            df["column_name"].str.lower().apply(
                lambda x: any(k in x for k in keywords)
            )
        ]

        print(
            selected[
                ["column_name", "datatype", "unit"]
            ].to_string(index=False)
        )

    except Exception as error:

        print(f"Error: {error}")

print("\nEUCLID CATALOG METADATA COLLECTION COMPLETE")
