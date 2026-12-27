
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from astropy.io import fits
from scipy.ndimage import gaussian_filter

# 1. Configuration

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "final_dataset"
OUTPUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(42)

SOURCE_DENSITY = 10  # galaxies per square arcminute
SHAPE_NOISE = 0.26  # per shear component
RESPONSIVITY = 0.85
SMOOTHING = 2.5  # pixels

# 2. Load galaxy properties and uncertainty

galaxies = pd.read_csv(
    ROOT / "data/sdss_dr19_master_catalog.csv",
    dtype={"Object_ID": str}
)

uncertainty = pd.read_csv(
    ROOT / "simulation/uncertainty/measurement_uncertainty.csv",
    dtype={"Object_ID": str}
)

dataset = galaxies.merge(
    uncertainty,
    on="Object_ID",
    how="left",
    validate="one_to_one"
)

dataset.to_csv(
    OUTPUT / "all_galaxies.csv",
    index=False
)

training = dataset[
    (dataset["Status"] == "Success")
    & np.isfinite(dataset["Measurement_Uncertainty"])
    & (dataset["Measurement_Uncertainty"] > 0)
].copy()

training.to_csv(
    OUTPUT / "model1_training_data.csv",
    index=False
)

print("Total galaxies:", len(dataset))
print("Training galaxies:", len(training))

# 3. Load convergence and shear maps

with fits.open(
    ROOT / "data/WLconv_z0.50_6829r.fits"
) as hdul:
    kappa = hdul[0].data.astype(float)
    angle = float(hdul[0].header["ANGLE"])
    source_z = float(hdul[0].header["Z"])

gamma1 = fits.getdata(
    ROOT / "results/massivenu/shear/gamma1.fits"
).astype(float)

gamma2 = fits.getdata(
    ROOT / "results/massivenu/shear/gamma2.fits"
).astype(float)

ny, nx = kappa.shape

# 4. Generate simulated background galaxies

area_arcmin2 = (angle * 60)**2

n_sources = rng.poisson(
    SOURCE_DENSITY * area_arcmin2
)

sample_indices = rng.integers(
    0, len(training), size=n_sources
)

sample = training.iloc[
    sample_indices
].reset_index(drop=True)

x = rng.integers(0, nx, size=n_sources)
y = rng.integers(0, ny, size=n_sources)

# SDSS properties are templates, not actual
# galaxies at these simulated sky positions.

sigma1 = (
    sample["Sigma_e1"].to_numpy()
    / (2 * RESPONSIVITY)
)

sigma2 = (
    sample["Sigma_e2"].to_numpy()
    / (2 * RESPONSIVITY)
)

# 5. Calculate reduced shear

g1 = gamma1 / (1 - kappa)
g2 = gamma2 / (1 - kappa)

true_g1 = g1[y, x]
true_g2 = g2[y, x]

# 6. Add intrinsic shape noise

intrinsic1 = rng.normal(
    0, SHAPE_NOISE, n_sources
)

intrinsic2 = rng.normal(
    0, SHAPE_NOISE, n_sources
)

# 7. Add measurement noise

measurement1 = rng.normal(0, sigma1)
measurement2 = rng.normal(0, sigma2)

observed1 = (
    true_g1 + intrinsic1 + measurement1
)

observed2 = (
    true_g2 + intrinsic2 + measurement2
)

# 8. Save simulated source catalog

catalog = pd.DataFrame({
    "Template_Object_ID": sample["Object_ID"],
    "Pixel_X": x,
    "Pixel_Y": y,
    "Source_Redshift": source_z,
    "Template_Redshift": sample["Redshift"],
    "SNR": sample["SNR"],
    "Ellipticity": sample["Ellipticity"],
    "Angular_Size": sample["Angular_Size"],
    "Magnitude_r": sample["Magnitude_r"],
    "PSF_Size": sample["PSF_Size"],
    "Measurement_Sigma1": sigma1,
    "Measurement_Sigma2": sigma2,
    "True_g1": true_g1,
    "True_g2": true_g2,
    "Observed_g1": observed1,
    "Observed_g2": observed2
})

catalog.to_csv(
    OUTPUT / "simulated_source_catalog.csv",
    index=False
)

# 9. Bin observed shear into pixels

counts = np.zeros((ny, nx))
sum1 = np.zeros((ny, nx))
sum2 = np.zeros((ny, nx))

np.add.at(counts, (y, x), 1)
np.add.at(sum1, (y, x), observed1)
np.add.at(sum2, (y, x), observed2)

# Smooth numerator and denominator separately

coverage = gaussian_filter(
    counts, SMOOTHING
)

smooth1 = gaussian_filter(
    sum1, SMOOTHING
)

smooth2 = gaussian_filter(
    sum2, SMOOTHING
)

mask = coverage > 1e-8

noisy1 = np.divide(
    smooth1,
    coverage,
    out=np.zeros_like(smooth1),
    where=mask
)

noisy2 = np.divide(
    smooth2,
    coverage,
    out=np.zeros_like(smooth2),
    where=mask
)

# 10. Save final maps

np.savez_compressed(
    OUTPUT / "pilot_lensing_dataset.npz",
    kappa=kappa,
    gamma1=gamma1,
    gamma2=gamma2,
    reduced_shear1=g1,
    reduced_shear2=g2,
    observed_shear1=noisy1,
    observed_shear2=noisy2,
    galaxy_count=counts,
    coverage=coverage,
    mask=mask,
    source_redshift=source_z,
    field_angle=angle,
    source_density=SOURCE_DENSITY,
    shape_noise=SHAPE_NOISE,
    responsivity=RESPONSIVITY,
    smoothing_pixels=SMOOTHING
)

# 11. Visualize results

fig, axes = plt.subplots(
    2, 2, figsize=(12, 10)
)

maps = [
    (g1, "True Reduced Shear 1"),
    (noisy1, "Observed Shear 1"),
    (g2, "True Reduced Shear 2"),
    (noisy2, "Observed Shear 2")
]

limit = np.percentile(
    np.abs(
        np.concatenate([
            g1.ravel(),
            g2.ravel(),
            noisy1.ravel(),
            noisy2.ravel()
        ])
    ),
    99
)

for ax, (array, title) in zip(
    axes.ravel(), maps
):
    im = ax.imshow(
        array,
        origin="lower",
        cmap="coolwarm",
        vmin=-limit,
        vmax=limit
    )

    ax.set_title(title)
    fig.colorbar(im, ax=ax)

plt.tight_layout()

plt.savefig(
    OUTPUT / "noise_comparison.png",
    dpi=300
)

plt.close()

# 12. Final report

print("\n========== FINAL DATASET ==========")

print("Training galaxies:", len(training))
print("Simulated sources:", n_sources)
print("Source redshift:", source_z)
print("Field angle:", angle)
print("Source density:", SOURCE_DENSITY)
print("Map dimensions:", kappa.shape)
print("Mean measurement sigma1:", sigma1.mean())
print("Mean measurement sigma2:", sigma2.mean())
print("Output directory:", OUTPUT)

print("\nPILOT DATASET PREPARATION COMPLETED")
