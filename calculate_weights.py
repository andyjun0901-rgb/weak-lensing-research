
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from xgboost import XGBRegressor

# 1. Configuration

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "model1/datasets"
MODELS = ROOT / "model1/saved_models"
OUTPUT = ROOT / "results/model1/weighting"

OUTPUT.mkdir(parents=True, exist_ok=True)

SHAPE_NOISE = 0.26
RESPONSIVITY = 0.85

FEATURES = [
    "SNR",
    "Ellipticity",
    "Redshift",
    "Angular_Size",
    "Magnitude_r",
    "PSF_Size",
    "Size_PSF_Ratio",
    "FracDeV",
    "Concentration"
]

TARGET = "Measurement_Uncertainty"

# 2. Load datasets

train = pd.read_csv(
    DATA / "train.csv",
    dtype={"Object_ID": str}
)

val = pd.read_csv(
    DATA / "validation.csv",
    dtype={"Object_ID": str}
)

test = pd.read_csv(
    DATA / "test.csv",
    dtype={"Object_ID": str}
)

train["Dataset"] = "Training"
val["Dataset"] = "Validation"
test["Dataset"] = "Test"

df = pd.concat(
    [train, val, test],
    ignore_index=True
)

assert df["Object_ID"].is_unique

# 3. Load final model

model = XGBRegressor()

model.load_model(
    str(MODELS / "XGBoost_tuned.json")
)

print("Final XGBoost model loaded")

# 4. Predict measurement uncertainty

df["Predicted_Uncertainty"] = np.maximum(
    model.predict(df[FEATURES]),
    0
)

# 5. Convert ellipticity uncertainty
#    into shear uncertainty

df["Predicted_Shear_Uncertainty"] = (
    df["Predicted_Uncertainty"]
    / (2 * RESPONSIVITY)
)

df["Actual_Shear_Uncertainty"] = (
    df[TARGET]
    / (2 * RESPONSIVITY)
)

# 6. Calculate weighting schemes

# Equal weighting

df["Uniform_Weight"] = 1.0

# ML inverse-variance weighting

df["ML_Weight"] = 1.0 / (
    SHAPE_NOISE**2
    + df["Predicted_Shear_Uncertainty"]**2
)

# Oracle weighting:
# uses simulation-derived uncertainty

df["Oracle_Weight"] = 1.0 / (
    SHAPE_NOISE**2
    + df["Actual_Shear_Uncertainty"]**2
)

# Conventional SNR-only weighting
# Calibrate measurement uncertainty
# using training galaxies only

train_snr = train["SNR"].to_numpy()

train_sigma = (
    train[TARGET].to_numpy()
    / (2 * RESPONSIVITY)
)

snr_constant = np.median(
    train_sigma * train_snr
)

df["Conventional_Shear_Uncertainty"] = (
    snr_constant / df["SNR"]
)

df["Conventional_Weight"] = 1.0 / (
    SHAPE_NOISE**2
    + df["Conventional_Shear_Uncertainty"]**2
)

# 7. Normalize weights within each split

weight_columns = [
    "Uniform_Weight",
    "Conventional_Weight",
    "ML_Weight",
    "Oracle_Weight"
]

for col in weight_columns:

    split_mean = df.groupby("Dataset")[col].transform("mean")

    df[f"{col}_Normalized"] = (
        df[col] / split_mean
    )

# 8. Save weighted galaxy catalogs

df.to_csv(
    OUTPUT / "weighted_galaxy_catalog.csv",
    index=False
)

test_df = df[
    df["Dataset"] == "Test"
].copy()

test_df.to_csv(
    OUTPUT / "weighted_test_catalog.csv",
    index=False
)

# 9. Compare weighting schemes
#    using held-out test galaxies

summary = []

for col in weight_columns:

    weights = test_df[col].to_numpy()

    effective_n = (
        weights.sum()**2
        / np.sum(weights**2)
    )

    # Expected variance of a weighted mean
    # under the adopted independent-noise model

    total_variance = (
        SHAPE_NOISE**2
        + test_df["Actual_Shear_Uncertainty"]
          .to_numpy()**2
    )

    expected_variance = (
        np.sum(weights**2 * total_variance)
        / weights.sum()**2
    )

    summary.append({
        "Weighting_Scheme": col,
        "Mean_Weight": weights.mean(),
        "Min_Weight": weights.min(),
        "Max_Weight": weights.max(),
        "Effective_Galaxy_Count": effective_n,
        "Expected_Mean_Variance": expected_variance,
        "Expected_Mean_Std": np.sqrt(
            expected_variance
        )
    })

summary_df = pd.DataFrame(summary)

summary_df.to_csv(
    OUTPUT / "weighting_summary.csv",
    index=False
)

# 10. Compare ML and oracle weights

ml_weights = test_df["ML_Weight"].to_numpy()

oracle_weights = test_df["Oracle_Weight"].to_numpy()

weight_rmse = np.sqrt(
    np.mean(
        (ml_weights - oracle_weights)**2
    )
)

weight_correlation = np.corrcoef(
    ml_weights,
    oracle_weights
)[0, 1]

# 11. Weight vs uncertainty

plt.figure(figsize=(8, 6))

plt.scatter(
    test_df["Predicted_Uncertainty"],
    test_df["ML_Weight"],
    alpha=0.6
)

plt.xlabel("Predicted Measurement Uncertainty")
plt.ylabel("Inverse-Variance Weight")
plt.title("Galaxy Uncertainty vs Weight")

plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "uncertainty_vs_weight.png",
    dpi=300
)

plt.close()

# 12. ML vs oracle weight comparison

plt.figure(figsize=(7, 7))

plt.scatter(
    oracle_weights,
    ml_weights,
    alpha=0.6
)

limit = max(
    oracle_weights.max(),
    ml_weights.max()
) * 1.05

plt.plot(
    [0, limit],
    [0, limit],
    "k--"
)

plt.xlabel("Oracle Weight")
plt.ylabel("ML Predicted Weight")
plt.title("ML vs Oracle Weight")

plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "ml_vs_oracle_weight.png",
    dpi=300
)

plt.close()

# 13. Weight distributions

plt.figure(figsize=(10, 6))

for col in weight_columns:

    plt.hist(
        test_df[f"{col}_Normalized"],
        bins=20,
        alpha=0.4,
        label=col
    )

plt.xlabel("Normalized Weight")
plt.ylabel("Galaxy Count")
plt.title("Weight Distribution Comparison")

plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT / "weight_distribution.png",
    dpi=300
)

plt.close()

# 14. Galaxy properties vs ML weight

fig, axes = plt.subplots(
    3, 3,
    figsize=(15, 12)
)

for ax, feature in zip(
    axes.flatten(),
    FEATURES
):

    ax.scatter(
        test_df[feature],
        test_df["ML_Weight"],
        alpha=0.6
    )

    ax.set_xlabel(feature)
    ax.set_ylabel("ML Weight")
    ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUTPUT / "galaxy_properties_vs_weight.png",
    dpi=300
)

plt.close()

# 15. Final results

print("\n========== WEIGHTING RESULTS ==========")

print("Total galaxies:", len(df))
print("Test galaxies:", len(test_df))

print("\nShape noise:", SHAPE_NOISE)
print("Responsivity:", RESPONSIVITY)
print("SNR calibration constant:", snr_constant)

print("\n========== WEIGHTING COMPARISON ==========")

print(summary_df.to_string(index=False))

print("\n========== ML WEIGHT VALIDATION ==========")

print("Weight RMSE:", weight_rmse)
print("ML-Oracle correlation:", weight_correlation)

print("\nResults saved to:", OUTPUT)

print("INVERSE-VARIANCE WEIGHTING COMPLETED")
