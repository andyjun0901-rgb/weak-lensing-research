
import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

GALAXY_FILE = ROOT / "data" / "sdss_dr19_galaxies_with_psf.csv"
MORPHOLOGY_FILE = ROOT / "data" / "sdss_morphology_raw.csv"

OUTPUT_FILE = ROOT / "data" / "sdss_dr19_galaxies_with_morphology.csv"

# Load datasets
galaxies = pd.read_csv(
    GALAXY_FILE,
    dtype={"Object_ID": str, "Field_ID": str}
)

morphology = pd.read_csv(
    MORPHOLOGY_FILE,
    dtype={"Object_ID": str},
    comment="#"
)

morphology.columns = morphology.columns.str.strip()
morphology["Object_ID"] = morphology["Object_ID"].str.strip()

print("===== INPUT DATA =====")
print("Total galaxies:", len(galaxies))
print("Morphology records:", len(morphology))
print("Unique morphology objects:",
      morphology["Object_ID"].nunique())

print("Duplicate morphology objects:",
      morphology["Object_ID"].duplicated().sum())

# Convert morphology values to numeric
for column in morphology.columns:
    if column != "Object_ID":
        morphology[column] = pd.to_numeric(
            morphology[column],
            errors="coerce"
        )

# Check for conflicting duplicate classifications
morphology = morphology.drop_duplicates()

if morphology["Object_ID"].duplicated().any():
    raise ValueError(
        "Conflicting morphology records detected."
    )

# Merge datasets
df = galaxies.merge(
    morphology,
    on="Object_ID",
    how="left",
    validate="one_to_one",
    indicator=True
)

df["Morphology_Available"] = df["_merge"].eq("both")
df = df.drop(columns="_merge")

# Preliminary morphology classification
df["Morphology"] = "Unclassified"

df.loc[
    df["Morphology_Available"],
    "Morphology"
] = "Uncertain"

df.loc[
    (df["Elliptical_Fraction"] >= 0.8) &
    (df["Morphology_Votes"] >= 20),
    "Morphology"
] = "Elliptical"

df.loc[
    (df["Spiral_Fraction"] >= 0.8) &
    (df["Morphology_Votes"] >= 20),
    "Morphology"
] = "Spiral"

df.loc[
    (df["Merger_Fraction"] >= 0.8) &
    (df["Morphology_Votes"] >= 20),
    "Morphology"
] = "Merger"

# Validation
matched = df["Morphology_Available"].sum()

print("\n===== MERGING RESULTS =====")
print("Total galaxies:", len(df))
print("Total parameters:", len(df.columns))
print("Matched galaxies:", matched)
print("Unmatched galaxies:", len(df) - matched)
print("Matching rate:", f"{matched / len(df):.2%}")

print("\n===== MORPHOLOGY DISTRIBUTION =====")
print(df["Morphology"].value_counts())

print("\n===== MORPHOLOGY STATISTICS =====")

columns = [
    "Morphology_Votes",
    "Elliptical_Fraction",
    "Spiral_Fraction",
    "Edge_On_Fraction",
    "Merger_Fraction"
]

print(df[columns].describe().T.to_string())

print("\n===== MATCHED VS UNMATCHED =====")

print(
    df.groupby("Morphology_Available")[
        ["Redshift", "Magnitude_r", "SNR", "Angular_Size"]
    ].mean()
)

# Save merged dataset
df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)
