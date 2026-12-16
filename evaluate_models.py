
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from tensorflow import keras
from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "model1/datasets"
MODELS = ROOT / "model1/saved_models"
OUTPUT = ROOT / "results/model1/final_evaluation"

OUTPUT.mkdir(parents=True, exist_ok=True)

TARGET = "Measurement_Uncertainty"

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

# 1. Load datasets

val = pd.read_csv(
    DATA / "validation.csv",
    dtype={"Object_ID": str}
)

test = pd.read_csv(
    DATA / "test.csv",
    dtype={"Object_ID": str}
)

X_val = val[FEATURES]
y_val = val[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

# 2. Load trained models

models = {
    "Mean Baseline": joblib.load(
        MODELS / "Mean_Baseline.joblib"
    ),
    "Linear Regression": joblib.load(
        MODELS / "Linear_Regression.joblib"
    ),
    "XGBoost": joblib.load(
        MODELS / "XGBoost.joblib"
    ),
    "MLP": keras.models.load_model(
        MODELS / "MLP.keras",
        compile=False
    ),
    "MLP Tuned": keras.models.load_model(
        MODELS / "MLP_tuned.keras",
        compile=False
    )
}

xgb_tuned = XGBRegressor()

xgb_tuned.load_model(
    str(MODELS / "XGBoost_tuned.json")
)

models["XGBoost Tuned"] = xgb_tuned

# 3. Prediction and evaluation

def predict(name, model, X):

    if isinstance(model, keras.Model):
        pred = model.predict(
            X.to_numpy(dtype=np.float32),
            verbose=0
        ).flatten()
    else:
        pred = model.predict(X)

    minimum = 0 if name.endswith("Tuned") else 1e-6

    return np.maximum(pred, minimum)


def evaluate(actual, predicted):

    return {
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "MAE": mean_absolute_error(
            actual, predicted
        ),
        "R2": r2_score(
            actual, predicted
        ),
        "Mean_Bias": np.mean(
            predicted - actual
        )
    }


# 4. Select final model using validation data

validation_results = []

for name, model in models.items():

    pred = predict(name, model, X_val)

    validation_results.append({
        "Model": name,
        **evaluate(y_val, pred)
    })

validation_metrics = pd.DataFrame(
    validation_results
).sort_values("RMSE")

best_model = validation_metrics.iloc[0]["Model"]

validation_metrics.to_csv(
    OUTPUT / "validation_metrics.csv",
    index=False
)

(OUTPUT / "selected_model.txt").write_text(best_model)

print("Selected model:", best_model)

# 5. Evaluate independent test dataset

results = []

predictions = pd.DataFrame({
    "Object_ID": test["Object_ID"],
    "Actual": y_test
})

for name, model in models.items():

    pred = predict(name, model, X_test)

    results.append({
        "Model": name,
        **evaluate(y_test, pred)
    })

    predictions[name] = pred

metrics = pd.DataFrame(results).sort_values("RMSE")

metrics.to_csv(
    OUTPUT / "test_metrics.csv",
    index=False
)

predictions.to_csv(
    OUTPUT / "test_predictions.csv",
    index=False
)

# 6. Actual vs predicted graphs

fig, axes = plt.subplots(
    2, 3, figsize=(15, 10)
)

limit = predictions.drop(
    columns=["Object_ID"]
).to_numpy().max() * 1.05

for ax, name in zip(
    axes.flatten(), models.keys()
):

    ax.scatter(
        y_test,
        predictions[name],
        alpha=0.6
    )

    ax.plot(
        [0, limit],
        [0, limit],
        "k--"
    )

    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)

    ax.set_xlabel("Actual Uncertainty")
    ax.set_ylabel("Predicted Uncertainty")
    ax.set_title(name)
    ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUTPUT / "test_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# 7. RMSE comparison

plt.figure(figsize=(10, 5))

plt.barh(
    metrics["Model"],
    metrics["RMSE"]
)

plt.gca().invert_yaxis()

plt.xlabel("Test RMSE")
plt.title("Final Model Performance")

plt.tight_layout()

plt.savefig(
    OUTPUT / "test_rmse_comparison.png",
    dpi=300
)

plt.close()

# 8. Residual analysis

residuals = predictions[best_model] - y_test

plt.figure(figsize=(8, 5))

plt.scatter(
    y_test,
    residuals,
    alpha=0.6
)

plt.axhline(
    0,
    linestyle="--",
    color="black"
)

plt.xlabel("Actual Uncertainty")
plt.ylabel("Predicted - Actual")
plt.title(f"Residual Analysis: {best_model}")

plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "residual_analysis.png",
    dpi=300
)

plt.close()

# 9. Final results

print("\n========== FINAL TEST RESULTS ==========")
print("Number of test galaxies:", len(test))
print(metrics.to_string(index=False))
print("\nSelected model:", best_model)
print("Results saved to:", OUTPUT)
print("FINAL MODEL EVALUATION COMPLETED")
