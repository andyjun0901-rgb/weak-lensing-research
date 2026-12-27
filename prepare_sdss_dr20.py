
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. CONFIGURATION
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

INPUT = (
    ROOT
    / "data_collection"
    / "data"
    / "raw"
    / "sdss_dr20_100k.csv"
)

OUTPUT_DIR = (
    ROOT
    / "data_collection"
    / "data"
    / "processed"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT = OUTPUT_DIR / "sdss_dr20_prepared.csv"

# ==========================================
# 2. LOAD DATA
# ==========================================

print("Loading SDSS DR20 data...", flush=True)

df = pd.read_csv(
    INPUT,
    dtype={"objID": str}
)

print("Original rows:", len(df))

# ==========================================
# 3. CHECK REQUIRED COLUMNS
# ==========================================

required = [
    "objID",
    "ra",
    "dec",
    "z",
    "zErr",
    "expAB_r",
    "petroMag_r",
    "petroMagErr_r",
    "petroFlux_r",
    "petroFluxIvar_r",
    "petroR50_r",
    "petroR90_r",
    "fracDeV_r",
    "psffwhm_r"
]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(
        f"Missing columns: {missing}"
    )

# ==========================================
# 4. NUMERIC CONVERSION
# ==========================================

numeric_columns = [
    col for col in required
    if col != "objID"
]

for col in numeric_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

# ==========================================
# 5. REMOVE INVALID DATA
# ==========================================

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=required
).copy()

df = df.drop_duplicates(
    subset=["objID"]
)

# ==========================================
# 6. QUALITY FILTERS
# ==========================================

df = df[
    (df["z"] > 0) &
    (df["z"] < 1) &

    (df["expAB_r"] > 0) &
    (df["expAB_r"] <= 1) &

    (df["petroMagErr_r"] > 0) &
    (df["petroFluxIvar_r"] > 0) &

    (df["petroR50_r"] > 0) &
    (df["petroR90_r"] > 0) &

    (df["psffwhm_r"] > 0) &

    (df["fracDeV_r"] >= 0) &
    (df["fracDeV_r"] <= 1)
].copy()

print("Valid rows:", len(df))

# ==========================================
# 7. FEATURE ENGINEERING
# ==========================================

# Axis ratio
df["Axis_Ratio"] = df["expAB_r"]

# Ellipticity
df["Ellipticity"] = 1 - df["Axis_Ratio"]

# Signal-to-noise ratio
df["SNR"] = (
    df["petroFlux_r"] *
    np.sqrt(df["petroFluxIvar_r"])
)

# Magnitude
df["Magnitude"] = df["petroMag_r"]

# Magnitude uncertainty
df["Magnitude_Error"] = df["petroMagErr_r"]

# Angular size
df["Angular_Size"] = df["petroR50_r"]

# PSF size
df["PSF_Size"] = df["psffwhm_r"]

# Concentration
df["Concentration"] = (
    df["petroR90_r"] /
    df["petroR50_r"]
)

# Redshift
df["Redshift"] = df["z"]

df["Redshift_Error"] = df["zErr"]

# Bulge-related profile parameter
df["FracDeV"] = df["fracDeV_r"]

# ==========================================
# 8. POSITION ANGLE
# ==========================================

# Position angle is not available in the
# current CSV. Do not invent it.

df["Position_Angle"] = np.nan

# ==========================================
# 9. FINAL FEATURE VALIDATION
# ==========================================

df = df[
    np.isfinite(df["SNR"]) &
    (df["SNR"] > 0) &
    np.isfinite(df["Concentration"]) &
    (df["Concentration"] > 0)
].copy()

# ==========================================
# 10. SELECT OUTPUT COLUMNS
# ==========================================

output_columns = [
    "objID",
    "ra",
    "dec",

    "Redshift",
    "Redshift_Error",

    "Ellipticity",
    "Axis_Ratio",
    "Position_Angle",

    "SNR",
    "Magnitude",
    "Magnitude_Error",

    "Angular_Size",
    "PSF_Size",

    "FracDeV",
    "Concentration",

    "petroFlux_r",
    "petroFluxIvar_r"
]

prepared = df[output_columns].copy()

prepared = prepared.rename(
    columns={
        "objID": "Object_ID"
    }
)

# ==========================================
# 11. SAVE
# ==========================================

prepared.to_csv(
    OUTPUT,
    index=False
)

# ==========================================
# 12. SUMMARY
# ==========================================

print("\n========== PREPARATION RESULTS ==========")

print("Original galaxies:", 100000)
print("Prepared galaxies:", len(prepared))
print("Removed galaxies:", 100000 - len(prepared))

print("\nColumns:")
print(prepared.columns.tolist())

print("\nMissing values:")
print(prepared.isna().sum())

print("\nFeature statistics:")
print(
    prepared[
        [
            "SNR",
            "Ellipticity",
            "Redshift",
            "Angular_Size",
            "PSF_Size",
            "Concentration"
        ]
    ].describe().round(4)
)

print("\nSaved to:")
print(OUTPUT)

print("\nPREPROCESSING COMPLETED")
