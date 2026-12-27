
import pandas as pd
import numpy as np
from pathlib import Path

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

FEATURE_FILE = (
    ROOT / "data_collection" / "data" /
    "processed" / "sdss_dr20_prepared.csv"
)

# Separate uncertainty output for DR20
UNCERTAINTY_FILE = (
    ROOT / "simulation" / "uncertainty_dr20_100k" /
    "measurement_uncertainty.csv"
)

OUTPUT_DIR = ROOT / "machine_learning"
OUTPUT_FILE = OUTPUT_DIR / "xgboost_dataset.csv"
REPORT_FILE = OUTPUT_DIR / "dataset_report.txt"

# ==================================================
# 2. FEATURE DEFINITION
# ==================================================

FEATURES = [
    "Ellipticity",
    "SNR",
    "Redshift",
    "Redshift_Error",
    "Magnitude",
    "Magnitude_Error",
    "Angular_Size",
    "PSF_Size",
    "FracDeV",
    "Concentration"
]

TARGET = "Measurement_Uncertainty"

# ==================================================
# 3. CHECK INPUT FILES
# ==================================================

print("=" * 55)
print("XGBOOST DATASET PREPARATION")
print("=" * 55)

if not FEATURE_FILE.exists():
    raise FileNotFoundError(
        f"Feature file not found: {FEATURE_FILE}"
    )

if not UNCERTAINTY_FILE.exists():
    raise FileNotFoundError(
        "Measurement uncertainty file not found.\n"
        f"Expected: {UNCERTAINTY_FILE}\n"
        "Run the DR20 measurement uncertainty simulation first."
    )

# ==================================================
# 4. LOAD DATA
# ==================================================

print("\nLoading SDSS features...", flush=True)

features_df = pd.read_csv(
    FEATURE_FILE,
    dtype={"Object_ID": str}
)

print("SDSS galaxies:", len(features_df))

print("\nLoading uncertainty labels...", flush=True)

labels_df = pd.read_csv(
    UNCERTAINTY_FILE,
    dtype={"Object_ID": str}
)

print("Uncertainty records:", len(labels_df))

# ==================================================
# 5. VALIDATE COLUMNS
# ==================================================

required_features = ["Object_ID"] + FEATURES

missing_features = [
    col for col in required_features
    if col not in features_df.columns
]

if missing_features:
    raise ValueError(
        f"Missing feature columns: {missing_features}"
    )

required_labels = [
    "Object_ID",
    TARGET,
    "Status"
]

missing_labels = [
    col for col in required_labels
    if col not in labels_df.columns
]

if missing_labels:
    raise ValueError(
        f"Missing label columns: {missing_labels}"
    )

# ==================================================
# 6. CHECK DUPLICATES
# ==================================================

if features_df["Object_ID"].duplicated().any():
    raise ValueError(
        "Duplicate Object_ID in feature dataset"
    )

if labels_df["Object_ID"].duplicated().any():
    raise ValueError(
        "Duplicate Object_ID in uncertainty dataset"
    )

# ==================================================
# 7. KEEP VALID UNCERTAINTY LABELS
# ==================================================

labels_df[TARGET] = pd.to_numeric(
    labels_df[TARGET],
    errors="coerce"
)

valid_labels = labels_df[
    (labels_df["Status"] == "Success") &
    np.isfinite(labels_df[TARGET]) &
    (labels_df[TARGET] > 0)
].copy()

print("\nValid uncertainty labels:", len(valid_labels))

# ==================================================
# 8. MERGE FEATURES AND LABELS
# ==================================================

print("\nMerging by Object_ID...", flush=True)

df = features_df.merge(
    valid_labels[["Object_ID", TARGET]],
    on="Object_ID",
    how="inner",
    validate="one_to_one"
)

print("Matched galaxies:", len(df))

if len(df) == 0:
    raise ValueError(
        "No matching galaxies found."
    )

# ==================================================
# 9. NUMERIC VALIDATION
# ==================================================

for col in FEATURES + [TARGET]:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

before = len(df)

df = df.dropna(
    subset=FEATURES + [TARGET]
).copy()

removed = before - len(df)

# ==================================================
# 10. PHYSICAL VALIDATION
# ==================================================

df = df[
    (df["SNR"] > 0) &
    (df["Ellipticity"] >= 0) &
    (df["Ellipticity"] < 1) &
    (df["Angular_Size"] > 0) &
    (df["PSF_Size"] > 0) &
    (df["FracDeV"] >= 0) &
    (df["FracDeV"] <= 1) &
    (df["Concentration"] > 0) &
    (df[TARGET] > 0)
].copy()

if len(df) == 0:
    raise ValueError("No valid training records remain.")

# ==================================================
# 11. SELECT FINAL COLUMNS
# ==================================================

final_columns = [
    "Object_ID"
] + FEATURES + [
    TARGET
]

dataset = df[final_columns].copy()

# ==================================================
# 12. SAVE DATASET
# ==================================================

dataset.to_csv(
    OUTPUT_FILE,
    index=False
)

# ==================================================
# 13. GENERATE REPORT
# ==================================================

report = []

report.append("XGBOOST DATASET REPORT")
report.append("=" * 45)

report.append(
    f"Original SDSS galaxies: {len(features_df)}"
)

report.append(
    f"Uncertainty records: {len(labels_df)}"
)

report.append(
    f"Valid uncertainty labels: {len(valid_labels)}"
)

report.append(
    f"Final dataset rows: {len(dataset)}"
)

report.append(
    f"Rows removed during cleaning: {removed}"
)

report.append(
    f"Number of features: {len(FEATURES)}"
)

report.append(
    f"Target: {TARGET}"
)

report.append("\nFeature statistics:")

report.append(
    dataset[FEATURES + [TARGET]]
    .describe()
    .to_string()
)

report.append("\nOutput:")
report.append(str(OUTPUT_FILE))

report_text = "\n".join(report)

REPORT_FILE.write_text(
    report_text,
    encoding="utf-8"
)

# ==================================================
# 14. FINAL SUMMARY
# ==================================================

print("\n" + report_text)

print("\nXGBOOST DATASET PREPARATION FINISHED")
