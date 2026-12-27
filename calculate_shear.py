
import os
import numpy as np
import matplotlib.pyplot as plt
from astropy.io import fits

# ============================================================
# 1. CONFIGURATION
# ============================================================

INPUT_PATH = "data/WLconv_z0.50_6829r.fits"

OUTPUT_DIR = "results/massivenu/shear"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ============================================================
# 2. LOAD CONVERGENCE MAP
# ============================================================

print("=" * 60)
print("LOADING MASSIVENU CONVERGENCE MAP")
print("=" * 60)

with fits.open(INPUT_PATH) as hdul:
    hdul.info()

    kappa = np.asarray(hdul[0].data, dtype=np.float64)
    header = hdul[0].header.copy()

if kappa.ndim != 2:
    raise ValueError("Convergence map must be two-dimensional.")

if not np.all(np.isfinite(kappa)):
    raise ValueError("Map contains invalid pixels. Handle them before FFT.")

ny, nx = kappa.shape

print("Map dimensions:", kappa.shape)
print("Mean convergence:", np.mean(kappa))
print("Standard deviation:", np.std(kappa))

# ============================================================
# 3. FOURIER TRANSFORM
# ============================================================

print("\nCalculating Fourier transform...")

kappa_fft = np.fft.fft2(kappa)

# Fourier frequencies
kx = 2 * np.pi * np.fft.fftfreq(nx)
ky = 2 * np.pi * np.fft.fftfreq(ny)

KX, KY = np.meshgrid(kx, ky)

K2 = KX**2 + KY**2

# Avoid division by zero at the zero-frequency mode
K2[0, 0] = 1.0

# ============================================================
# 4. CALCULATE SHEAR COMPONENTS
# ============================================================

print("Calculating shear components...")

# Fourier-space Kaiser-Squires relations
D1 = (KX**2 - KY**2) / K2
D2 = (2 * KX * KY) / K2

# Set zero-frequency modes to zero
D1[0, 0] = 0.0
D2[0, 0] = 0.0

gamma1_fft = D1 * kappa_fft
gamma2_fft = D2 * kappa_fft

# Transform back to real space
gamma1 = np.fft.ifft2(gamma1_fft).real
gamma2 = np.fft.ifft2(gamma2_fft).real

# ============================================================
# 5. CALCULATE SHEAR MAGNITUDE
# ============================================================

gamma_magnitude = np.sqrt(
    gamma1**2 + gamma2**2
)

# ============================================================
# 6. SAVE FITS FILES
# ============================================================

print("\nSaving FITS files...")

outputs = {
    "gamma1": gamma1,
    "gamma2": gamma2,
    "gamma_magnitude": gamma_magnitude
}

for name, array in outputs.items():

    output_header = header.copy()

    output_header["BUNIT"] = "dimensionless"
    output_header["HISTORY"] = (
        "Derived from convergence using Fourier-space "
        "Kaiser-Squires relation."
    )

    output_path = os.path.join(
        OUTPUT_DIR,
        f"{name}.fits"
    )

    fits.writeto(
        output_path,
        array.astype(np.float32),
        header=output_header,
        overwrite=True
    )

    print("Saved:", output_path)

# ============================================================
# 7. PRINT STATISTICS
# ============================================================

print("\n" + "=" * 60)
print("SHEAR STATISTICS")
print("=" * 60)

for name, array in outputs.items():

    print(f"\n{name.upper()}")

    print("Mean:", np.mean(array))
    print("Std:", np.std(array))
    print("Min:", np.min(array))
    print("Max:", np.max(array))

# ============================================================
# 8. VISUALIZE THREE MAPS
# ============================================================

print("\nCreating visualization...")

fig, axes = plt.subplots(
    1, 3,
    figsize=(18, 6)
)

# Convergence
limit_kappa = np.percentile(
    np.abs(kappa), 99
)

im0 = axes[0].imshow(
    kappa,
    origin="lower",
    cmap="magma",
    vmin=-limit_kappa,
    vmax=limit_kappa
)

axes[0].set_title("Convergence (Kappa)")
fig.colorbar(im0, ax=axes[0], fraction=0.046)

# Gamma 1
limit1 = np.percentile(
    np.abs(gamma1), 99
)

im1 = axes[1].imshow(
    gamma1,
    origin="lower",
    cmap="coolwarm",
    vmin=-limit1,
    vmax=limit1
)

axes[1].set_title("Shear Component Gamma 1")
fig.colorbar(im1, ax=axes[1], fraction=0.046)

# Gamma 2
limit2 = np.percentile(
    np.abs(gamma2), 99
)

im2 = axes[2].imshow(
    gamma2,
    origin="lower",
    cmap="coolwarm",
    vmin=-limit2,
    vmax=limit2
)

axes[2].set_title("Shear Component Gamma 2")
fig.colorbar(im2, ax=axes[2], fraction=0.046)

for ax in axes:
    ax.set_xlabel("Pixel X")
    ax.set_ylabel("Pixel Y")

plt.suptitle(
    "MassiveNuS: Convergence and Derived Shear Maps",
    fontsize=15
)

plt.tight_layout()

plot_path = os.path.join(
    OUTPUT_DIR,
    "convergence_shear_comparison.png"
)

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("Saved:", plot_path)

# ============================================================
# 9. FINAL VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("VALIDATION")
print("=" * 60)

print("Original shape:", kappa.shape)
print("Gamma 1 shape:", gamma1.shape)
print("Gamma 2 shape:", gamma2.shape)

print(
    "All shear values finite:",
    np.all(np.isfinite(gamma1))
    and np.all(np.isfinite(gamma2))
)

print("\nSHEAR CALCULATION COMPLETED")
