
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

df = pd.read_csv(
    ROOT / "data/sdss_dr19_galaxies_complete.csv"
)

# Inspect unusually low Specific SFR values
print("===== SPECIFIC SFR BELOW -10 =====")

low_ssfr = df[df["Specific_SFR"] < -10][
    ["Object_ID", "SpecObjID", "Specific_SFR",
     "Stellar_Mass_FSPS", "SFR"]
]

print(low_ssfr.to_string(index=False))

print("\nCount:", len(low_ssfr))

# Compare metallicity estimates
print("\n===== STELLAR METALLICITY COMPARISON =====")

cols = [
    "Stellar_Metallicity",
    "Stellar_Metallicity_Mean"
]

print(df[cols].describe())

print("\nCorrelation:")
print(df[cols].corr())

print("\n===== METALLICITY UNIQUE VALUES =====")

for col in cols:
    print(f"\n{col}")
    print(df[col].value_counts().head(15))
