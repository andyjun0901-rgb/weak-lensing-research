
import os
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=RuntimeWarning)

# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

MASTER_PATH = "data/sdss_dr19_master_catalog.csv"

UNCERTAINTY_PATH = (
    "simulation/uncertainty/measurement_uncertainty.csv"
)

OUTPUT_DIR = "results/uncertainty_analysis"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 60)
print("LOADING RESEARCH DATA")
print("=" * 60)

master = pd.read_csv(
    MASTER_PATH,
    dtype={"Object_ID": "string"}
)

uncertainty = pd.read_csv(
    UNCERTAINTY_PATH,
    dtype={"Object_ID": "string"}
)

print(f"Master catalog: {len(master)} galaxies")
print(f"Uncertainty data: {len(uncertainty)} galaxies")

# Check duplicate IDs
print("\nDuplicate Object IDs:")
print("Master:", master["Object_ID"].duplicated().sum())
print("Uncertainty:", uncertainty["Object_ID"].duplicated().sum())

# ============================================================
# 3. MERGE DATASETS
# ============================================================

print("\n" + "=" * 60)
print("MERGING DATASETS")
print("=" * 60)

data = master.merge(
    uncertainty,
    on="Object_ID",
    how="inner",
    validate="one_to_one",
    suffixes=("_master", "_uncertainty")
)

print(f"Matched galaxies: {len(data)}")
print(f"Unmatched master galaxies: {len(master) - len(data)}")

# Save merged dataset
data.to_csv(
    os.path.join(OUTPUT_DIR, "merged_uncertainty_data.csv"),
    index=False
)

# ============================================================
# 4. DEFINE VARIABLES
# ============================================================

features = [
    "Ellipticity",
    "Axis_Ratio",
    "SNR",
    "Magnitude_r",
    "Angular_Size",
    "Radius_90",
    "PSF_Size",
    "Size_PSF_Ratio",
    "Concentration",
    "FracDeV",
    "Redshift",
    "Redshift_Error",
    "Stellar_Mass_FSPS",
    "Stellar_Metallicity",
    "Specific_SFR",
    "SFR",
    "Gas_Metallicity",
    "Elliptical_Fraction",
    "Spiral_Fraction",
    "Merger_Fraction",
    "GZ2_t03_bar_a06_bar_fraction",
    "GZ2_t04_spiral_a08_spiral_fraction",
    "GZ2_t08_odd_feature_a22_irregular_fraction"
]

features = [
    col for col in features
    if col in data.columns
]

target = "Measurement_Uncertainty"

# Convert numeric variables
for col in features + [
    target,
    "Success_Rate",
    "Sigma_e1",
    "Sigma_e2",
    "Bias_e1",
    "Bias_e2",
    "RMSE_e1",
    "RMSE_e2"
]:
    if col in data.columns:
        data[col] = pd.to_numeric(
            data[col], errors="coerce"
        )

# ============================================================
# 5. DATA QUALITY ANALYSIS
# ============================================================

print("\n" + "=" * 60)
print("DATA QUALITY")
print("=" * 60)

print("\nStatus counts:")
print(data["Status"].value_counts(dropna=False))

print("\nMissing values:")
missing = data[features + [target]].isna().sum()

missing.to_csv(
    os.path.join(OUTPUT_DIR, "missing_values.csv")
)

print(missing.to_string())

# ============================================================
# 6. SELECT SUCCESSFUL MEASUREMENTS
# ============================================================

valid = data[
    (data["Status"] == "Success")
    & data[target].notna()
    & np.isfinite(data[target])
].copy()

print("\n" + "=" * 60)
print("VALID MEASUREMENTS")
print("=" * 60)

print(f"Successful galaxies: {len(valid)}")

print("\nUncertainty statistics:")
print(valid[target].describe())

valid[target].describe().to_csv(
    os.path.join(OUTPUT_DIR, "uncertainty_statistics.csv")
)

# ============================================================
# 7. UNCERTAINTY DISTRIBUTION
# ============================================================

plt.figure(figsize=(9, 6))

plt.hist(
    valid[target],
    bins=35,
    edgecolor="black",
    alpha=0.8
)

plt.xlabel("Measurement Uncertainty")
plt.ylabel("Number of Galaxies")
plt.title("Distribution of Galaxy Shape Measurement Uncertainty")

plt.tight_layout()
plt.savefig(
    os.path.join(OUTPUT_DIR, "uncertainty_distribution.png"),
    dpi=300
)
plt.close()

# ============================================================
# 8. FEATURE VS UNCERTAINTY
# ============================================================

print("\n" + "=" * 60)
print("FEATURE CORRELATIONS")
print("=" * 60)

correlations = []

for feature in features:

    subset = valid[[feature, target]].dropna()

    subset = subset[
        np.isfinite(subset[feature])
        & np.isfinite(subset[target])
    ]

    if len(subset) < 10:
        continue

    pearson = subset[feature].corr(
        subset[target], method="pearson"
    )

    spearman = subset[feature].corr(
        subset[target], method="spearman"
    )

    correlations.append({
        "Feature": feature,
        "Sample_Size": len(subset),
        "Pearson_Correlation": pearson,
        "Spearman_Correlation": spearman
    })

    # Scatter plot
    plt.figure(figsize=(8, 6))

    plt.scatter(
        subset[feature],
        subset[target],
        alpha=0.5,
        s=18
    )

    plt.xlabel(feature)
    plt.ylabel("Measurement Uncertainty")
    plt.title(f"{feature} vs. Measurement Uncertainty")

    plt.tight_layout()

    safe_name = feature.replace("/", "_")

    plt.savefig(
        os.path.join(
            OUTPUT_DIR,
            f"{safe_name}_vs_uncertainty.png"
        ),
        dpi=300
    )

    plt.close()

correlation_df = pd.DataFrame(correlations)

correlation_df = correlation_df.sort_values(
    "Spearman_Correlation",
    key=lambda x: x.abs(),
    ascending=False
)

correlation_df.to_csv(
    os.path.join(OUTPUT_DIR, "feature_correlations.csv"),
    index=False
)

print(correlation_df.to_string(index=False))

# ============================================================
# 9. SUCCESS VS LOW VALIDITY COMPARISON
# ============================================================

print("\n" + "=" * 60)
print("STATUS COMPARISON")
print("=" * 60)

comparison_features = [
    col for col in features
    if col in data.columns
]

status_summary = data.groupby("Status")[
    comparison_features + ["Success_Rate"]
].agg(["count", "mean", "median"])

status_summary.to_csv(
    os.path.join(OUTPUT_DIR, "status_comparison.csv")
)

print(status_summary.to_string())

# Status count graph
status_counts = data["Status"].value_counts()

plt.figure(figsize=(8, 5))

status_counts.plot(
    kind="bar",
    edgecolor="black"
)

plt.xlabel("Measurement Status")
plt.ylabel("Number of Galaxies")
plt.title("Galaxy Measurement Status")

plt.xticks(rotation=20)
plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "status_distribution.png"),
    dpi=300
)

plt.close()

# ============================================================
# 10. CORRELATION MATRIX
# ============================================================

matrix_columns = features + [
    target,
    "Success_Rate"
]

matrix_columns = [
    col for col in matrix_columns
    if col in valid.columns
]

corr_matrix = valid[matrix_columns].corr(
    method="spearman"
)

corr_matrix.to_csv(
    os.path.join(OUTPUT_DIR, "correlation_matrix.csv")
)

plt.figure(figsize=(15, 12))

plt.imshow(
    corr_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    aspect="auto"
)

plt.colorbar(label="Spearman Correlation")

plt.xticks(
    range(len(matrix_columns)),
    matrix_columns,
    rotation=90,
    fontsize=7
)

plt.yticks(
    range(len(matrix_columns)),
    matrix_columns,
    fontsize=7
)

plt.title("Galaxy Properties Correlation Matrix")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "correlation_matrix.png"),
    dpi=300
)

plt.close()

# ============================================================
# 11. BIAS AND RMSE ANALYSIS
# ============================================================

error_columns = [
    "Bias_e1",
    "Bias_e2",
    "RMSE_e1",
    "RMSE_e2",
    "Sigma_e1",
    "Sigma_e2",
    "Measurement_Uncertainty",
    "Success_Rate"
]

error_columns = [
    col for col in error_columns
    if col in data.columns
]

error_summary = data.groupby("Status")[
    error_columns
].agg(["count", "mean", "median", "std"])

error_summary.to_csv(
    os.path.join(OUTPUT_DIR, "error_analysis.csv")
)

print("\nError analysis:")
print(error_summary.to_string())

# ============================================================
# 12. FINAL REPORT
# ============================================================

print("\n" + "=" * 60)
print("ANALYSIS COMPLETED")
print("=" * 60)

print(f"Total matched galaxies: {len(data)}")
print(f"Successful galaxies: {len(valid)}")
print(f"Analyzed features: {len(features)}")

print("\nResults saved to:")
print(OUTPUT_DIR)

print("\nGenerated files:")
for filename in sorted(os.listdir(OUTPUT_DIR)):
    print(" -", filename)

print("\nUNCERTAINTY ANALYSIS FINISHED")
