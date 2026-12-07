
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data" / "sdss_dr19_galaxies.csv",
    dtype={"Field_ID": str, "Object_ID": str}
)

field_ids = df["Field_ID"].unique()

ids = ",\n".join(
    f"CAST('{field_id}' AS BIGINT)"
    for field_id in field_ids
)

query = f"""
SELECT
    fieldID AS Field_ID,
    psfWidth_r AS PSF_Size
FROM Field
WHERE fieldID IN (
{ids}
)
"""

output = ROOT / "data_collection" / "psf_query.sql"

output.write_text(query, encoding="utf-8")

print("Unique fields:", len(field_ids))
print("SQL query saved to:", output)
