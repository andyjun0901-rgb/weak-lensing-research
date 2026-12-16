
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import shap

from xgboost import XGBRegressor

# 1. Configuration

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "model1/datasets"
MODELS = ROOT / "model1/saved_models"
OUTPUT = ROOT / "results/model1/shap_analysis"

OUTPUT.mkdir(parents=True, exist_ok=True)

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

# 2. Load validation dataset

val = pd.read_csv(
    DATA / "validation.csv",
    dtype={"Object_ID": str}
)

X = val[FEATURES]

print("Number of galaxies:", len(X))

# 3. Load final XGBoost model

model = XGBRegressor()

model.load_model(
    str(MODELS / "XGBoost_tuned.json")
)

print("XGBoost model loaded")

# 4. Calculate SHAP values

explainer = shap.TreeExplainer(model)

shap_values = explainer(X)

print("SHAP values calculated")

# 5. Feature importance

importance = pd.DataFrame({
    "Feature": FEATURES,

    "Mean_Absolute_SHAP": np.abs(
        shap_values.values
    ).mean(axis=0),

    "Mean_SHAP": shap_values.values.mean(axis=0)
})

importance = importance.sort_values(
    "Mean_Absolute_SHAP",
    ascending=False
).reset_index(drop=True)

importance["Importance_Percent"] = (
    importance["Mean_Absolute_SHAP"]
    / importance["Mean_Absolute_SHAP"].sum()
    * 100
)

importance.insert(
    0, "Rank", range(1, len(importance) + 1)
)

importance.to_csv(
    OUTPUT / "shap_feature_importance.csv",
    index=False
)

# 6. Save individual SHAP values

individual = pd.DataFrame(
    shap_values.values,
    columns=[f"SHAP_{f}" for f in FEATURES]
)

individual.insert(
    0, "Object_ID", val["Object_ID"]
)

individual["Base_Value"] = shap_values.base_values

individual["Raw_Prediction"] = model.predict(X)

individual["Actual_Uncertainty"] = (
    val["Measurement_Uncertainty"]
)

individual.to_csv(
    OUTPUT / "individual_shap_values.csv",
    index=False
)

# 7. SHAP importance bar plot

shap.plots.bar(
    shap_values,
    max_display=len(FEATURES),
    show=False
)

plt.tight_layout()

plt.savefig(
    OUTPUT / "shap_importance.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

# 8. SHAP beeswarm plot

shap.plots.beeswarm(
    shap_values,
    max_display=len(FEATURES),
    show=False
)

plt.tight_layout()

plt.savefig(
    OUTPUT / "shap_beeswarm.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close("all")

# 9. Dependence plots for every feature

dependence_dir = OUTPUT / "dependence_plots"

dependence_dir.mkdir(exist_ok=True)

for feature in FEATURES:

    shap.plots.scatter(
        shap_values[:, feature],
        show=False
    )

    plt.axhline(
        0,
        color="black",
        linestyle="--",
        alpha=0.5
    )

    plt.tight_layout()

    plt.savefig(
        dependence_dir / f"{feature}_dependence.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

# 10. Individual galaxy explanations

predictions = model.predict(X)

ordered = np.argsort(predictions)

examples = {
    "low_uncertainty": int(ordered[0]),

    "median_uncertainty": int(
        ordered[len(ordered) // 2]
    ),

    "high_uncertainty": int(ordered[-1])
}

example_results = []

for name, idx in examples.items():

    shap.plots.waterfall(
        shap_values[idx],
        max_display=len(FEATURES),
        show=False
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"{name}_waterfall.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close("all")

    example_results.append({
        "Example": name,
        "Object_ID": val.iloc[idx]["Object_ID"],
        "Predicted_Uncertainty": predictions[idx],
        "Actual_Uncertainty":
            val.iloc[idx]["Measurement_Uncertainty"]
    })

pd.DataFrame(example_results).to_csv(
    OUTPUT / "example_galaxies.csv",
    index=False
)

# 11. Verify SHAP additivity

reconstructed = (
    shap_values.base_values
    + shap_values.values.sum(axis=1)
)

max_error = np.max(
    np.abs(reconstructed - predictions)
)

# 12. Final results

print("\n========== SHAP FEATURE IMPORTANCE ==========")

print(importance.to_string(index=False))

print("\n========== SHAP VALIDATION ==========")

print("Maximum additivity error:", max_error)

print("\nMost important feature:",
      importance.iloc[0]["Feature"])

print("Results saved to:", OUTPUT)

print("SHAP ANALYSIS COMPLETED")
