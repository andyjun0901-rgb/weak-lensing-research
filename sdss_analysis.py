
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "sdss_dr19_galaxies.csv"

OUTPUT_DIR = ROOT / "results" / "sdss_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(
    DATA_FILE,
    dtype={
        "Object_ID": str,
        "Field_ID": str
    }
)

print("\n===== DATASET INFORMATION =====")
print("Number of galaxies:", len(df))
print("Number of columns:", len(df.columns))

print("\n===== MISSING VALUES =====")
print(df.isna().sum())

print("\n===== DUPLICATE OBJECTS =====")
print(df["Object_ID"].duplicated().sum())

parameters = [
    "Redshift",
    "Redshift_Error",
    "Magnitude_r",
    "Magnitude_Error_r",
    "Angular_Size",
    "Ellipticity",
    "SNR",
    "Concentration",
    "FracDeV",
    "Position_Angle"
]

print("\n===== STATISTICAL SUMMARY =====")
print(df[parameters].describe().T)

print("\n===== INVALID VALUES =====")
print("Redshift:", (df["Redshift"] <= 0).sum())
print("Angular Size:", (df["Angular_Size"] <= 0).sum())
print("SNR:", (df["SNR"] <= 0).sum())
print("Ellipticity:", (
    (df["Ellipticity"] < 0) |
    (df["Ellipticity"] >= 1)
).sum())

# Generate distribution graphs
for parameter in parameters:

    values = df[parameter].replace(
        [np.inf, -np.inf], np.nan
    ).dropna()

    plt.figure(figsize=(8, 5))

    plt.hist(
        values,
        bins=40,
        edgecolor="black",
        alpha=0.8
    )

    plt.xlabel(parameter)
    plt.ylabel("Number of Galaxies")
    plt.title(f"Distribution of {parameter}")

    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"{parameter}_distribution.png",
        dpi=300
    )

    plt.close()

# Save statistical summary
df[parameters].describe().T.to_csv(
    OUTPUT_DIR / "statistical_summary.csv"
)

print("\nAnalysis completed.")
print("Results saved to:", OUTPUT_DIR)

print("\n===== DETAILED STATISTICS =====")
print(df[parameters].describe().T.to_string())

print("\n===== SNR DISTRIBUTION =====")

snr_bins = [0, 1, 5, 10, 20, 50, 100, np.inf]

snr_labels = [
    "0-1",
    "1-5",
    "5-10",
    "10-20",
    "20-50",
    "50-100",
    "100+"
]

snr_groups = pd.cut(
    df["SNR"],
    bins=snr_bins,
    labels=snr_labels
)

print(snr_groups.value_counts().sort_index())

print("\n===== POTENTIALLY PROBLEMATIC DATA =====")

print("SNR below 1:", (df["SNR"] < 1).sum())
print("SNR below 5:", (df["SNR"] < 5).sum())
print("SNR below 10:", (df["SNR"] < 10).sum())

print("Magnitude error above 1:",
      (df["Magnitude_Error_r"] > 1).sum())

print("Ellipticity above 0.8:",
      (df["Ellipticity"] > 0.8).sum())

print("Angular size below 0.5 arcsec:",
      (df["Angular_Size"] < 0.5).sum())

print("Negative redshift error:",
      (df["Redshift_Error"] < 0).sum())

print("Invalid concentration:",
      (df["Concentration"] < 1).sum())