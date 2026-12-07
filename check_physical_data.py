
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = ROOT / "data" / "sdss_dr19_galaxies_complete.csv"

df = pd.read_csv(FILE)

columns = [
    "Stellar_Mass_FSPS",
    "Stellar_Mass_Error",
    "Stellar_Metallicity",
    "Specific_SFR",
    "Stellar_Mass_MPAJHU",
    "SFR",
    "Gas_Metallicity",
]

print("Total galaxies:", len(df))
print("\n===== VALID DATA COUNTS =====")

for col in columns:
    if col in df.columns:
        valid = df[col].notna().sum()
        missing = df[col].isna().sum()

        print(f"\n{col}")
        print(f"Valid: {valid}")
        print(f"Missing: {missing}")
        print(f"Coverage: {valid / len(df) * 100:.1f}%")

print("\n===== SUMMARY STATISTICS =====")
print(df[columns].describe().T)
