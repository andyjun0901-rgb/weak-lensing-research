
import os
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

# Load MassiveNuS convergence map
FILE_PATH = "data/WLconv_z0.50_6829r.fits"

OUTPUT_DIR = "results/massivenu"
os.makedirs(OUTPUT_DIR, exist_ok=True)

with fits.open(FILE_PATH) as hdul:
    hdul.info()
    kappa = np.asarray(hdul[0].data, dtype=float)

# Validate
if kappa.ndim != 2:
    raise ValueError(f"Expected 2D map, got {kappa.shape}")

valid = np.isfinite(kappa)

if not valid.any():
    raise ValueError("No valid pixels found.")

print("\n========== MAP INFORMATION ==========")
print("Shape:", kappa.shape)
print("Valid pixels:", valid.sum())
print("Mean:", np.nanmean(kappa))
print("Std:", np.nanstd(kappa))
print("Min:", np.nanmin(kappa))
print("Max:", np.nanmax(kappa))

# Visualization
plt.figure(figsize=(9, 8))

image = plt.imshow(
    kappa,
    origin="lower",
    cmap="magma",
    interpolation="nearest"
)

plt.colorbar(image, label="Convergence (kappa)")
plt.title("MassiveNuS Ground-Truth Convergence Map")
plt.xlabel("Pixel X")
plt.ylabel("Pixel Y")

plt.tight_layout()

plt.savefig(
    os.path.join(OUTPUT_DIR, "convergence_map.png"),
    dpi=300
)

plt.savefig(
    os.path.join(OUTPUT_DIR, "convergence_map.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Graph saved successfully!")

print("\nSaved convergence_map.png")
