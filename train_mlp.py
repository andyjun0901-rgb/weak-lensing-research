
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

from tensorflow import keras
from tensorflow.keras import layers
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score
)

# 1. Configuration

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "model1/datasets"
OUTPUT = ROOT / "results/model1"
MODELS = ROOT / "model1/saved_models"

OUTPUT.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

keras.utils.set_random_seed(42)

# 2. Load datasets

train = pd.read_csv(DATA / "train.csv")
val = pd.read_csv(DATA / "validation.csv")

TARGET = "Measurement_Uncertainty"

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
print("Input features:", len(FEATURES))

# 3. Normalize input features

normalizer = layers.Normalization(axis=-1)
normalizer.adapt(X_train)

# 4. Build MLP model

model = keras.Sequential([
    keras.Input(shape=(len(FEATURES),)),

    normalizer,

    layers.Dense(32, activation="relu"),
    layers.Dense(16, activation="relu"),

    layers.Dense(1, activation="softplus")
])

# 5. Compile model

model.compile(
    optimizer=keras.optimizers.Adam(
        learning_rate=0.001
    ),
    loss="mse",
    metrics=["mae"]
)

model.summary()

# 6. Early stopping

early_stopping = keras.callbacks.EarlyStopping(
    monitor="val_loss",
    patience=25,
    restore_best_weights=True
)

# 7. Train model

history = model.fit(
    X_train,
    y_train,
    validation_data=(X_val, y_val),
    epochs=300,
    batch_size=32,
    callbacks=[early_stopping],
    verbose=1
)

# 8. Evaluate validation performance

pred = model.predict(
    X_val,
    verbose=0
).flatten()

rmse = np.sqrt(
    mean_squared_error(y_val, pred)
)

mae = mean_absolute_error(y_val, pred)
r2 = r2_score(y_val, pred)

print("\n========== MLP RESULTS ==========")
print("RMSE:", rmse)
print("MAE:", mae)
print("R2:", r2)

# 9. Save trained model

model.save(MODELS / "MLP.keras")

pd.DataFrame({
    "Feature": FEATURES
}).to_csv(
    MODELS / "MLP_features.csv",
    index=False
)

# 10. Save metrics

metrics = pd.DataFrame([{
    "Model": "MLP",
    "RMSE": rmse,
    "MAE": mae,
    "R2": r2
}])

metrics.to_csv(
    OUTPUT / "mlp_validation_metrics.csv",
    index=False
)

pd.DataFrame({
    "Actual": y_val,
    "MLP": pred
}).to_csv(
    OUTPUT / "mlp_predictions.csv",
    index=False
)

# 11. Save learning history

pd.DataFrame(history.history).to_csv(
    OUTPUT / "mlp_training_history.csv",
    index=False
)

# 12. Plot training and validation loss

plt.figure(figsize=(8, 5))

plt.plot(
    history.history["loss"],
    label="Training Loss"
)

plt.plot(
    history.history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("MLP Learning Curve")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "mlp_learning_curve.png",
    dpi=300
)

plt.close()

# 13. Actual vs predicted

limit = max(y_val.max(), pred.max())

plt.figure(figsize=(6, 6))
plt.scatter(y_val, pred, alpha=0.6)

plt.plot(
    [0, limit],
    [0, limit],
    "k--"
)

plt.xlabel("Actual Uncertainty")
plt.ylabel("Predicted Uncertainty")
plt.title("MLP: Actual vs Predicted")
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig(
    OUTPUT / "mlp_actual_vs_predicted.png",
    dpi=300
)

plt.close()

# 14. Compare all models

baseline = pd.read_csv(
    OUTPUT / "validation_metrics.csv"
)

comparison = pd.concat(
    [baseline, metrics],
    ignore_index=True
)

comparison.to_csv(
    OUTPUT / "all_model_comparison.csv",
    index=False
)

print("\n========== ALL MODEL COMPARISON ==========")
print(comparison.to_string(index=False))

print("\nMLP TRAINING COMPLETED")
