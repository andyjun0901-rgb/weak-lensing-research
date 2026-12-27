
import os
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

# ============================================================
# 1. PATHS
# ============================================================

KAPPA_PATH = "data/WLconv_z0.50_6829r.fits"

GAMMA1_PATH = "results/massivenu/shear/gamma1.fits"
GAMMA2_PATH = "results/massivenu/shear/gamma2.fits"

OUTPUT_DIR = "results/massivenu/validation"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD MAPS
# ============================================================

def load_map(path):
    with fits.open(path) as hdul:
        return np.asarray(hdul[0].data, dtype=np.float64)

kappa = load_map(KAPPA_PATH)
gamma1 = load_map(GAMMA1_PATH)
gamma2 = load_map(GAMMA2_PATH)

if not (
    kappa.shape == gamma1.shape == gamma2.shape
):
    raise ValueError("Map dimensions do not match.")

if not all(
    np.all(np.isfinite(x))
    for x in [kappa, gamma1, gamma2]
):
    raise ValueError("Non-finite values detected.")

ny, nx = kappa.shape

print("Loaded all maps:", kappa.shape)

# ============================================================
# 3. FOURIER TRANSFORM
# ============================================================

g1_fft = np.fft.fft2(gamma1)
g2_fft = np.fft.fft2(gamma2)

kx = 2 * np.pi * np.fft.fftfreq(nx)
ky = 2 * np.pi * np.fft.fftfreq(ny)

KX, KY = np.meshgrid(kx, ky)

K2 = KX**2 + KY**2

K2[0, 0] = 1.0

D1 = (KX**2 - KY**2) / K2
D2 = (2 * KX * KY) / K2

D1[0, 0] = 0.0
D2[0, 0] = 0.0

# ============================================================
# 4. RECONSTRUCT KAPPA
# ============================================================

print("\nReconstructing convergence...")

kappa_fft = D1 * g1_fft + D2 * g2_fft

kappa_reconstructed = np.fft.ifft2(
    kappa_fft
).real

# ============================================================
# 5. CALCULATE RESIDUAL
# ============================================================

# The zero-frequency mode was removed.
# Compare maps after subtracting their means.

original_centered = kappa - np.mean(kappa)

reconstructed_centered = (
    kappa_reconstructed
    - np.mean(kappa_reconstructed)
)

residual = (
    original_centered
    - reconstructed_centered
)

mse = np.mean(residual**2)
rmse = np.sqrt(mse)

correlation = np.corrcoef(
    original_centered.flatten(),
    reconstructed_centered.flatten()
)[0, 1]

print("\n========== RECONSTRUCTION METRICS ==========")

print("MSE:", mse)
print("RMSE:", rmse)
print("Correlation:", correlation)

print(
    "Original std:",
    np.std(original_centered)
)

print(
    "Reconstructed std:",
    np.std(reconstructed_centered)
)

# ============================================================
# 6. B-MODE VALIDATION
# ============================================================

print("\nCalculating B-mode...")

bmode_fft = -D2 * g1_fft + D1 * g2_fft

bmode = np.fft.ifft2(bmode_fft).real

print("B-mode mean:", np.mean(bmode))
print("B-mode std:", np.std(bmode))
print("B-mode maximum:", np.max(np.abs(bmode)))

# ============================================================
# 7. SAVE REDUCED SHEAR MAPS
# ============================================================

print("\nCalculating reduced shear...")

denominator = 1.0 - kappa

if np.any(denominator <= 0):
    raise ValueError(
        "1 - kappa must be positive for reduced shear."
    )

g1 = gamma1 / denominator
g2 = gamma2 / denominator

fits.writeto(
    os.path.join(OUTPUT_DIR, "reduced_shear_g1.fits"),
    g1.astype(np.float32),
    overwrite=True
)

fits.writeto(
    os.path.join(OUTPUT_DIR, "reduced_shear_g2.fits"),
    g2.astype(np.float32),
    overwrite=True
)

# ============================================================
# 8. SAVE RECONSTRUCTED MAPS
# ============================================================

fits.writeto(
    os.path.join(
        OUTPUT_DIR,
        "reconstructed_kappa.fits"
    ),
    kappa_reconstructed.astype(np.float32),
    overwrite=True
)

fits.writeto(
    os.path.join(OUTPUT_DIR, "bmode.fits"),
    bmode.astype(np.float32),
    overwrite=True
)

# ============================================================
# 9. VISUALIZATION
# ============================================================

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 6)
)

maps = [
    (original_centered, "Original Kappa"),
    (reconstructed_centered, "Reconstructed Kappa"),
    (residual, "Reconstruction Residual")
]

for ax, (array, title) in zip(axes, maps):

    limit = np.percentile(
        np.abs(array), 99
    )

    im = ax.imshow(
        array,
        origin="lower",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit
    )

    ax.set_title(title)
    ax.set_xlabel("Pixel X")
    ax.set_ylabel("Pixel Y")

    fig.colorbar(im, ax=ax)

plt.suptitle(
    "Kaiser-Squires Reconstruction Validation"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_DIR,
        "reconstruction_validation.png"
    ),
    dpi=300
)

plt.close()

# ============================================================
# 10. FINAL REPORT
# ============================================================

print("\n========== VALIDATION COMPLETED ==========")

print("MSE:", mse)
print("RMSE:", rmse)
print("Correlation:", correlation)
print("B-mode std:", np.std(bmode))

print("\nSaved results to:", OUTPUT_DIR)
