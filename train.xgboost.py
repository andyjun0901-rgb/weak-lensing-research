
import pandas as pd
import numpy as np
import json
import joblib
import time

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_FILE = (
    ROOT / "machine_learning" /
    "xgboost_dataset.csv"
)

OUTPUT_DIR = ROOT / "machine_learning" / "results"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEED = 2027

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
# 2. LOAD DATA
# ==================================================

print("=" * 55)
print("XGBOOST TRAINING")
print("=" * 55)

if not DATA_FILE.exists():
    raise FileNotFoundError(DATA_FILE)

df = pd.read_csv(
    DATA_FILE,
    dtype={"Object_ID": str}
)

print("Dataset size:", len(df))

# ==================================================
# 3. VALIDATE DATA
# ==================================================

required = ["Object_ID"] + FEATURES + [TARGET]

missing = [
    col for col in required
    if col not in df.columns
]

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df["Object_ID"].duplicated().any():
    raise ValueError("Duplicate Object_ID detected")

X = df[FEATURES].copy()
y = df[TARGET].copy()

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Invalid feature values")

if not np.isfinite(y.to_numpy()).all():
    raise ValueError("Invalid target values")

if (y <= 0).any():
    raise ValueError("Nonpositive uncertainty values")

# ==================================================
# 4. TRAIN / VALIDATION / TEST SPLIT
# ==================================================

print("\nSplitting dataset...")

X_train, X_temp, y_train, y_temp, id_train, id_temp = (
    train_test_split(
        X,
        y,
        df["Object_ID"],
        test_size=0.30,
        random_state=SEED
    )
)

X_val, X_test, y_val, y_test, id_val, id_test = (
    train_test_split(
        X_temp,
        y_temp,
        id_temp,
        test_size=0.50,
        random_state=SEED
    )
)

print("Training:", len(X_train))
print("Validation:", len(X_val))
print("Testing:", len(X_test))

# ==================================================
# 5. MODEL
# ==================================================

print("\nTraining XGBoost...")

model = XGBRegressor(
    objective="reg:squarederror",
    n_estimators=800,
    learning_rate=0.03,
    max_depth=5,
    min_child_weight=5,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_alpha=0.05,
    reg_lambda=1.0,
    random_state=SEED,
    n_jobs=-1,
    eval_metric="rmse",
    early_stopping_rounds=50
)

start = time.time()

model.fit(
    X_train,
    y_train,
    eval_set=[(X_val, y_val)],
    verbose=100
)

print(
    "\nTraining time:",
    round(time.time() - start, 2),
    "seconds"
)

# ==================================================
# 6. VALIDATION AND TEST
# ==================================================

def evaluate(name, actual, predicted):

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    mae = mean_absolute_error(
        actual,
        predicted
    )

    r2 = r2_score(
        actual,
        predicted
    )

    print(f"\n{name} RESULTS")
    print("-" * 35)
    print("MAE:", round(mae, 6))
    print("RMSE:", round(rmse, 6))
    print("R2:", round(r2, 6))

    return {
        "Dataset": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

val_predictions = model.predict(X_val)
test_predictions = model.predict(X_test)

val_metrics = evaluate(
    "VALIDATION",
    y_val,
    val_predictions
)

test_metrics = evaluate(
    "TEST",
    y_test,
    test_predictions
)

# ==================================================
# 7. SAVE MODEL
# ==================================================

model_path = OUTPUT_DIR / "xgboost_model.json"

model.save_model(model_path)

print("\nModel saved:", model_path)

# ==================================================
# 8. FEATURE IMPORTANCE
# ==================================================

importance = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

importance.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

print("\nFEATURE IMPORTANCE")
print(importance.to_string(index=False))

# ==================================================
# 9. SAVE PREDICTIONS
# ==================================================

predictions = pd.DataFrame({

    "Object_ID": id_test.to_numpy(),

    "Actual_Uncertainty": y_test.to_numpy(),

    "Predicted_Uncertainty": test_predictions,

    "Absolute_Error": np.abs(
        y_test.to_numpy() - test_predictions
    )

})

predictions.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

# ==================================================
# 10. SAVE METRICS
# ==================================================

metrics = pd.DataFrame([
    val_metrics,
    test_metrics
])

metrics.to_csv(
    OUTPUT_DIR / "model_metrics.csv",
    index=False
)

# ==================================================
# 11. SAVE TRAINING INFORMATION
# ==================================================

training_info = {

    "random_seed": SEED,

    "features": FEATURES,

    "target": TARGET,

    "training_samples": len(X_train),

    "validation_samples": len(X_val),

    "test_samples": len(X_test),

    "best_iteration": int(
        model.best_iteration
    ),

    "best_validation_rmse": float(
        model.best_score
    )

}

with open(
    OUTPUT_DIR / "training_info.json",
    "w"
) as f:

    json.dump(
        training_info,
        f,
        indent=4
    )

print("\n" + "=" * 55)
print("XGBOOST TRAINING COMPLETED")
print("=" * 55)

print("Results folder:", OUTPUT_DIR)
