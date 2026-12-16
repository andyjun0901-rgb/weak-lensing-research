
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent

INPUT = ROOT / "data/final_dataset/model1_training_data.csv"
OUTPUT = ROOT / "model1/datasets"

OUTPUT.mkdir(parents=True, exist_ok=True)

# Load dataset
df = pd.read_csv(INPUT, dtype={"Object_ID": str})

# Select input features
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

# Keep only required columns
data = df[["Object_ID"] + FEATURES + [TARGET]].copy()

# Remove invalid values
data = data.replace([np.inf, -np.inf], np.nan)
data = data.dropna()
data = data[data[TARGET] > 0]

if data["Object_ID"].duplicated().any():
    raise ValueError("Duplicate galaxy IDs detected.")

# Split into training and temporary datasets
train, temp = train_test_split(
    data,
    test_size=0.30,
    random_state=42
)

# Split temporary dataset into validation and test
val, test = train_test_split(
    temp,
    test_size=0.50,
    random_state=42
)

# Save datasets
train.to_csv(OUTPUT / "train.csv", index=False)
val.to_csv(OUTPUT / "validation.csv", index=False)
test.to_csv(OUTPUT / "test.csv", index=False)

# Print summary
print("========== DATA PREPARATION ==========")
print("Original galaxies:", len(df))
print("Valid galaxies:", len(data))
print("Training:", len(train))
print("Validation:", len(val))
print("Test:", len(test))
print("Number of features:", len(FEATURES))
print("Target:", TARGET)

print("\nTarget statistics:")
print(data[TARGET].describe())

print("\nSaved to:", OUTPUT)
print("DATA PREPARATION COMPLETED")
