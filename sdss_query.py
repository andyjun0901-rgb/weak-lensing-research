
import pandas as pd
from astroquery.sdss import SDSS
from astropy.table import Table
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

original = pd.read_csv(
    DATA_DIR / "sdss_dr19_galaxies.csv",
    dtype={"Object_ID": str}
)

ids = original["Object_ID"].dropna().unique().tolist()

print("Original galaxies:", len(ids))

CHUNK_SIZE = 50
all_results = []

for start in range(0, len(ids), CHUNK_SIZE):
    chunk = ids[start:start + CHUNK_SIZE]

    id_list = ", ".join(chunk)

    query = f"""
    SELECT
        p.objID AS Object_ID,
        s.specObjID AS SpecObjID,
        s.z AS Redshift_New,
        s.zErr AS Redshift_Error_New
    FROM PhotoObj AS p
    JOIN SpecObj AS s
        ON s.bestObjID = p.objID
    WHERE p.objID IN ({id_list})
        AND s.class = 'GALAXY'
        AND s.zWarning = 0
        AND s.z > 0
    """

    print(f"Querying {start + 1}-{start + len(chunk)} / {len(ids)}")

    response = SDSS.query_sql_async(
        query,
        data_release=19,
        timeout=120,
        cache=False
    )

    response.raise_for_status()

    table = Table.read(
        response.text,
        format="ascii.csv",
        comment="#"
    )

    all_results.append(table.to_pandas())
    time.sleep(0.5)

result = pd.concat(all_results, ignore_index=True)

result["Object_ID"] = result["Object_ID"].astype(str)
result["SpecObjID"] = result["SpecObjID"].astype(str)

print("Retrieved records:", len(result))
print("Duplicate Object_IDs:",
      result["Object_ID"].duplicated().sum())

if result["Object_ID"].duplicated().any():
    raise ValueError("Duplicate spectra found. Resolve before merging.")

merged = original.merge(
    result,
    on="Object_ID",
    how="left",
    validate="one_to_one"
)

output = DATA_DIR / "sdss_dr19_galaxies_with_specid.csv"
merged.to_csv(output, index=False)

print("\nOriginal rows:", len(original))
print("Final rows:", len(merged))
print("Matched:", merged["SpecObjID"].notna().sum())
print("Missing:", merged["SpecObjID"].isna().sum())
print("Saved:", output)
