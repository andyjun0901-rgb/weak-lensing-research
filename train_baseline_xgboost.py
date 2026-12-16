
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

from xgboost import XGBRegressor

# 1. Paths

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "model1/datasets"
OUTPUT = ROOT / "results/model1"
MODELS = ROOT / "model1/saved_models"

OUTPUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

# 2. Load datasets

train = pd.read_csv(DATA / "train.csv")
val = pd.read_csv(DATA / "validation.csv")

TARGET = "Measurement_Uncertainty"

FEATURES = [
    c for c in train.columns
    if c not in ["Object_ID", TARGET]
]

X_train = train[FEATURES]
y_train = train[TARGET]

X_val = val[FEATURES]
y_val = val[TARGET]

print("Training galaxies:", len(train))
print("Validation galaxies:", len(val))
print("Features:", FEATURES)

# 3. Define models

models = {
    "Mean_Baseline": DummyRegressor(
        strategy="mean"
    ),

    "Linear_Regression": make_pipeline(
        StandardScaler(),
        LinearRegression()
    ),

    "XGBoost": XGBRegressor(
        objective="reg:squarederror",
        n_estimators=200,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        random_state=42,
        n_jobs=4
    )
}

# 4. Train and evaluate

results = []
predictions = pd.DataFrame({
    "Actual": y_val.to_numpy()
})

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    pred = model.predict(X_val)

    # Uncertainty cannot be negative
    pred = np.maximum(pred, 1e-6)

    rmse = np.sqrt(
        mean_squared_error(y_val, pred)
    )

    mae = mean_absolute_error(y_val, pred)
    r2 = r2_score(y_val, pred)

    results.append({
        "Model": name,
        "RMSE": rmse,
        "MAE": mae,
        "R2": r2
    })

    predictions[name] = pred

    joblib.dump(
        model,
        MODELS / f"{name}.joblib"
    )

    print("RMSE:", rmse)
    print("MAE:", mae)
    print("R2:", r2)

# 5. Save results

results_df = pd.DataFrame(results)

results_df.to_csv(
    OUTPUT / "validation_metrics.csv",
    index=False
)

predictions.to_csv(
    OUTPUT / "validation_predictions.csv",
    index=False
)

# 6. Actual vs predicted plots

fig, axes = plt.subplots(
    1, 3, figsize=(16, 5)
)

limit = max(
    predictions.max().max(),
    0.01
)

for ax, name in zip(axes, models):

    ax.scatter(
        predictions["Actual"],
        predictions[name],
        alpha=0.6
    )

    ax.plot(
        [0, limit],
        [0, limit],
        linestyle="--",
        color="black"
    )

    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)

    ax.set_xlabel("Actual Uncertainty")
    ax.set_ylabel("Predicted Uncertainty")
    ax.set_title(name)
    ax.grid(alpha=0.2)

plt.tight_layout()

plt.savefig(
    OUTPUT / "actual_vs_predicted.png",
    dpi=300
)

plt.close()

# 7. Final report

print("\n========== MODEL COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nResults saved to:", OUTPUT)
print("TRAINING COMPLETED")
