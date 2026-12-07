
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Load existing SDSS dataset
sdss = pd.read_csv(
    ROOT / "data/sdss_dr19_galaxies_with_morphology.csv",
    dtype={"Object_ID": str, "Field_ID": str}
)

# Load Galaxy Zoo 2 dataset
gz2 = pd.read_csv(
    ROOT / "data/galaxy_zoo_2.csv",
    dtype={"dr8objid": str}
)

# Clean column names
sdss.columns = sdss.columns.str.strip()
gz2.columns = gz2.columns.str.strip()

# Rename ID column
gz2 = gz2.rename(columns={"dr8objid": "Object_ID"})

sdss["Object_ID"] = sdss["Object_ID"].str.strip()
gz2["Object_ID"] = gz2["Object_ID"].str.strip()

# Remove identical duplicate rows
gz2 = gz2.drop_duplicates()

# Check for conflicting duplicate IDs
if gz2["Object_ID"].duplicated().any():
    raise ValueError("Duplicate Galaxy Zoo 2 IDs detected.")

# Add GZ2 prefix to distinguish from existing data
gz2 = gz2.rename(columns={
    col: "GZ2_" + col
    for col in gz2.columns
    if col != "Object_ID"
})

# Merge datasets
merged = sdss.merge(
    gz2,
    on="Object_ID",
    how="left",
    validate="one_to_one",
    indicator=True
)

merged["GZ2_Available"] = merged["_merge"] == "both"
merged = merged.drop(columns=["_merge"])

# Verify coordinate agreement
matched = merged[merged["GZ2_Available"]].copy()

ra1 = np.radians(matched["RA"])
ra2 = np.radians(matched["GZ2_ra"])
dec1 = np.radians(matched["DEC"])
dec2 = np.radians(matched["GZ2_dec"])

a = (
    np.sin((dec2 - dec1) / 2)**2
    + np.cos(dec1) * np.cos(dec2)
    * np.sin((ra2 - ra1) / 2)**2
)

separation = np.degrees(
    2 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))
) * 3600

merged.loc[matched.index, "GZ2_Separation_Arcsec"] = separation

# Save combined dataset
output = ROOT / "data/sdss_dr19_galaxies_with_gz2.csv"

merged.to_csv(output, index=False)

# Print results
print("\n===== GALAXY ZOO 2 MERGE RESULTS =====")
print("Original SDSS galaxies:", len(sdss))
print("Galaxy Zoo 2 records:", len(gz2))
print("Final galaxies:", len(merged))
print("Total columns:", len(merged.columns))

print("\nMatched galaxies:", merged["GZ2_Available"].sum())
print("Unmatched galaxies:", (~merged["GZ2_Available"]).sum())
print("Matching rate:", merged["GZ2_Available"].mean() * 100, "%")

print("\n===== COORDINATE VALIDATION =====")
print("Mean separation:", separation.mean(), "arcsec")
print("Maximum separation:", separation.max(), "arcsec")
print("Separation > 1 arcsec:", (separation > 1).sum())

print("\n===== GALAXY ZOO 2 STATISTICS =====")
print(gz2.select_dtypes(include="number").describe().T)

print("\nSaved to:", output)
