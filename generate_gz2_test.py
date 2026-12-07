import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data/sdss_dr19_galaxies_with_morphology.csv",
    dtype={"Object_ID": str}
)

ids = df["Object_ID"].dropna().unique()

id_list = ",\n".join(
    f"CAST('{obj}' AS BIGINT)" for obj in ids
)

query = f"""
SELECT
    dr8objid,
    ra,
    dec,
    total_classifications,
    total_votes,
    t01_smooth_or_features_a01_smooth_fraction,
    t01_smooth_or_features_a02_features_or_disk_fraction,
    t02_edgeon_a04_yes_fraction,
    t03_bar_a06_bar_fraction,
    t04_spiral_a08_spiral_fraction,
    t05_bulge_prominence_a11_just_noticeable_fraction,
    t05_bulge_prominence_a12_obvious_fraction,
    t05_bulge_prominence_a13_dominant_fraction,
    t07_rounded_a16_completely_round_fraction,
    t08_odd_feature_a22_irregular_fraction,
    t08_odd_feature_a24_merger_fraction,
    t10_arms_winding_a28_tight_fraction,
    t10_arms_winding_a29_medium_fraction,
    t10_arms_winding_a30_loose_fraction
FROM zoo2MainSpecz
WHERE dr8objid IN (
    {id_list}
)
"""

output = ROOT / "data_collection/gz2_extract.sql"
output.write_text(query, encoding="utf-8")

print("Total IDs:", len(ids))
print("SQL saved:", output)