
from pathlib import Path
from itertools import product
import json
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from xgboost import XGBRegressor

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# 1. Configuration

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "model1/datasets"
OUTPUT = ROOT / "results/model1/tuning"
MODELS = ROOT / "model1/saved_models"

OUTPUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

SEED = 42
TARGET = "Measurement_Uncertainty"

start_time = time.time()

# 2. Load data

train = pd.read_csv(DATA / "train.csv")
val = pd.read_csv(DATA / "validation.csv")

FEATURES = [
    c for c in train.columns
    if c not in ["Object_ID", TARGET]
]

X_train = train[FEATURES].to_numpy(dtype=np.float32)
y_train = train[TARGET].to_numpy(dtype=np.float32)

X_val = val[FEATURES].to_numpy(dtype=np.float32)
y_val = val[TARGET].to_numpy(dtype=np.float32)

print("Training galaxies:", len(train))
print("Validation galaxies:", len(val))
print("Features:", FEATURES)

if not np.isfinite(X_train).all():
    raise ValueError("Invalid training features")

if not np.isfinite(X_val).all():
    raise ValueError("Invalid validation features")


# 3. Evaluation function

def evaluate(actual, predicted):

    return {
        "RMSE": float(np.sqrt(
            mean_squared_error(actual, predicted)
        )),
        "MAE": float(
            mean_absolute_error(actual, predicted)
        ),
        "R2": float(
            r2_score(actual, predicted)
        )
    }


# 4. XGBoost hyperparameter tuning

print("\n========== XGBOOST TUNING ==========")

xgb_results = []

best_xgb_rmse = float("inf")
best_xgb_params = None

xgb_grid = list(product(
    [200, 400, 600],
    [2, 3, 5],
    [0.01, 0.05, 0.1],
    [0.8, 1.0]
))

for i, (trees, depth, lr, subsample) in enumerate(
    xgb_grid, start=1
):

    params = {
        "n_estimators": trees,
        "max_depth": depth,
        "learning_rate": lr,
        "subsample": subsample
    }

    model = XGBRegressor(
        **params,
        objective="reg:squarederror",
        random_state=SEED,
        n_jobs=-1,
        tree_method="hist"
    )

    model.fit(X_train, y_train)

    pred = np.maximum(
        model.predict(X_val), 0
    )

    metrics = evaluate(y_val, pred)

    xgb_results.append({
        **params,
        **metrics
    })

    print(
        f"XGBoost {i}/{len(xgb_grid)} | "
        f"RMSE: {metrics['RMSE']:.6f}"
    )

    if metrics["RMSE"] < best_xgb_rmse:

        best_xgb_rmse = metrics["RMSE"]
        best_xgb_params = params.copy()

        model.save_model(
            str(MODELS / "XGBoost_tuned.json")
        )

    pd.DataFrame(xgb_results).sort_values(
        "RMSE"
    ).to_csv(
        OUTPUT / "xgboost_tuning_results.csv",
        index=False
    )


# 5. MLP hyperparameter tuning

print("\n========== MLP TUNING ==========")

mlp_results = []

best_mlp_rmse = float("inf")
best_mlp_params = None

mlp_grid = list(product(
    [(16, 8), (32, 16), (64, 32)],
    [0.001, 0.003],
    [16, 32],
    [0.0, 0.1]
))

for i, (neurons, lr, batch, dropout) in enumerate(
    mlp_grid, start=1
):

    keras.backend.clear_session()
    keras.utils.set_random_seed(SEED)

    normalizer = layers.Normalization(axis=-1)
    normalizer.adapt(X_train)

    model = keras.Sequential([
        keras.Input(shape=(len(FEATURES),)),
        normalizer
    ])

    for units in neurons:

        model.add(
            layers.Dense(units, activation="relu")
        )

        if dropout > 0:
            model.add(layers.Dropout(dropout))

    model.add(
        layers.Dense(1, activation="softplus")
    )

    model.compile(
        optimizer=keras.optimizers.Adam(
            learning_rate=lr
        ),
        loss="mse",
        metrics=["mae"]
    )

    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=25,
        restore_best_weights=True
    )

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=300,
        batch_size=batch,
        callbacks=[early_stopping],
        verbose=0
    )

    pred = model.predict(
        X_val, verbose=0
    ).flatten()

    metrics = evaluate(y_val, pred)

    params = {
        "hidden_layers": list(neurons),
        "learning_rate": lr,
        "batch_size": batch,
        "dropout": dropout
    }

    mlp_results.append({
        **params,
        "Epochs": len(history.history["loss"]),
        "Best_Epoch": int(
            np.argmin(history.history["val_loss"]) + 1
        ),
        **metrics
    })

    print(
        f"MLP {i}/{len(mlp_grid)} | "
        f"Layers: {neurons} | "
        f"LR: {lr} | "
        f"RMSE: {metrics['RMSE']:.6f}"
    )

    if metrics["RMSE"] < best_mlp_rmse:

        best_mlp_rmse = metrics["RMSE"]
        best_mlp_params = params.copy()

        model.save(
            MODELS / "MLP_tuned.keras"
        )

        pd.DataFrame(history.history).to_csv(
            OUTPUT / "best_mlp_history.csv",
            index=False
        )

    pd.DataFrame(mlp_results).sort_values(
        "RMSE"
    ).to_csv(
        OUTPUT / "mlp_tuning_results.csv",
        index=False
    )


# 6. Save best hyperparameters

with open(
    OUTPUT / "best_hyperparameters.json", "w"
) as f:

    json.dump({
        "XGBoost": best_xgb_params,
        "MLP": best_mlp_params,
        "Features": FEATURES
    }, f, indent=4)


# 7. Compare original and tuned models

original = pd.read_csv(
    ROOT / "results/model1/all_model_comparison.csv"
)

xgb_best = pd.DataFrame(xgb_results).sort_values(
    "RMSE"
).iloc[0]

mlp_best = pd.DataFrame(mlp_results).sort_values(
    "RMSE"
).iloc[0]

tuned = pd.DataFrame([
    {
        "Model": "XGBoost Tuned",
        "RMSE": xgb_best["RMSE"],
        "MAE": xgb_best["MAE"],
        "R2": xgb_best["R2"]
    },
    {
        "Model": "MLP Tuned",
        "RMSE": mlp_best["RMSE"],
        "MAE": mlp_best["MAE"],
        "R2": mlp_best["R2"]
    }
])

comparison = pd.concat(
    [original, tuned],
    ignore_index=True
)

comparison = comparison.sort_values("RMSE")

comparison.to_csv(
    OUTPUT / "tuned_model_comparison.csv",
    index=False
)


# 8. Visualization

plt.figure(figsize=(10, 5))

plt.barh(
    comparison["Model"],
    comparison["RMSE"]
)

plt.gca().invert_yaxis()
plt.xlabel("Validation RMSE")
plt.title("Model Performance After Hyperparameter Tuning")
plt.tight_layout()

plt.savefig(
    OUTPUT / "tuned_model_comparison.png",
    dpi=300
)

plt.close()


# 9. Final results

print("\n========== BEST XGBOOST PARAMETERS ==========")
print(best_xgb_params)

print("\n========== BEST MLP PARAMETERS ==========")
print(best_mlp_params)

print("\n========== FINAL MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

print(
    "\nTotal time:",
    round((time.time() - start_time) / 60, 2),
    "minutes"
)

print("Results saved to:", OUTPUT)
print("HYPERPARAMETER TUNING COMPLETED")
