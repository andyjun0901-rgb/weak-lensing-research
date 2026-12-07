
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "data" / "sdss_dr19_galaxies_with_psf.csv"
)

df = pd.read_csv(
    INPUT_FILE,
    dtype={"Object_ID": str, "Field_ID": str}
)

object_ids = df["Object_ID"].unique()

ids = ",\n".join(
    f"CAST('{object_id}' AS BIGINT)"
    for object_id in object_ids
)

query = f"""
SELECT
    objid AS Object_ID,
    nvote AS Morphology_Votes,
    p_el AS Elliptical_Fraction,
    p_cw AS Clockwise_Spiral_Fraction,
    p_acw AS Anticlockwise_Spiral_Fraction,
    p_edge AS Edge_On_Fraction,
    p_dk AS Unknown_Fraction,
    p_mg AS Merger_Fraction,
    p_cs AS Spiral_Fraction
FROM zooSpec
WHERE objid IN (
{ids}
)
"""

output = (
    ROOT / "data_collection" / "morphology_query.sql"
)

output.write_text(query, encoding="utf-8")

print("Total galaxy IDs:", len(object_ids))
print("SQL query saved to:", output)
