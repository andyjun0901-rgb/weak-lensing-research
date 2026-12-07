
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GALAXY_FILE = ROOT / "data" / "sdss_dr19_galaxies.csv"
PSF_FILE = ROOT / "data" / "sdss_psf_raw.csv"
OUTPUT_FILE = ROOT / "data" / "sdss_dr19_galaxies_with_psf.csv"

# Load galaxy catalog
galaxies = pd.read_csv(
    GALAXY_FILE,
    dtype={"Object_ID": str, "Field_ID": str}
)

# Load PSF catalog
psf = pd.read_csv(
    PSF_FILE,
    dtype=str,
    comment="#"
)

psf.columns = psf.columns.str.strip()

psf["Field_ID"] = psf["Field_ID"].str.strip()

psf["PSF_Size"] = pd.to_numeric(
    psf["PSF_Size"],
    errors="coerce"
)

print("===== INPUT DATA =====")
print("Total galaxies:", len(galaxies))
print("Unique galaxy fields:", galaxies["Field_ID"].nunique())
print("PSF records:", len(psf))
print("Unique PSF fields:", psf["Field_ID"].nunique())
print("Duplicate PSF fields:", psf["Field_ID"].duplicated().sum())

# Validate PSF data
psf.loc[
    (psf["PSF_Size"] <= 0) |
    (~np.isfinite(psf["PSF_Size"])),
    "PSF_Size"
] = np.nan

# Merge catalogs
df = galaxies.merge(
    psf[["Field_ID", "PSF_Size"]],
    on="Field_ID",
    how="left",
    validate="many_to_one"
)

# Calculate relative galaxy size
df["Size_PSF_Ratio"] = (
    df["Angular_Size"] / df["PSF_Size"]
)

# Validate merged dataset
print("\n===== MERGING RESULTS =====")
print("Total galaxies:", len(df))
print("Total parameters:", len(df.columns))
print("Galaxies with PSF:", df["PSF_Size"].notna().sum())
print("Missing PSF:", df["PSF_Size"].isna().sum())
print("Duplicate galaxies:", df["Object_ID"].duplicated().sum())

print("\n===== PSF STATISTICS =====")
print(df["PSF_Size"].describe())

print("\n===== SIZE / PSF RATIO =====")
print(df["Size_PSF_Ratio"].describe())

print("\n===== RESOLUTION ANALYSIS =====")
print("Ratio below 0.5:",
      (df["Size_PSF_Ratio"] < 0.5).sum())

print("Ratio below 1:",
      (df["Size_PSF_Ratio"] < 1).sum())

print("Ratio above 2:",
      (df["Size_PSF_Ratio"] > 2).sum())

# Save dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)
