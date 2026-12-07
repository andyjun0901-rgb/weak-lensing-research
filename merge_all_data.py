
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

# ==========================================
# 1. FILE PATHS
# ==========================================

GALAXY_FILE = DATA_DIR / "sdss_dr19_galaxies_with_gz2.csv"

PHYSICAL_FILE = DATA_DIR / "sdss_dr19_galaxies_complete.csv"

IMAGE_FILE = DATA_DIR / "galaxy_images" / "image_manifest.csv"

OUTPUT_FILE = DATA_DIR / "sdss_dr19_master_catalog.csv"

SUMMARY_FILE = DATA_DIR / "master_catalog_summary.csv"

ID_TYPES = {
    "Object_ID": str,
    "Field_ID": str,
    "SpecObjID": str
}

# ==========================================
# 2. LOAD DATA
# ==========================================

galaxies = pd.read_csv(
    GALAXY_FILE,
    dtype=ID_TYPES
)

physical = pd.read_csv(
    PHYSICAL_FILE,
    dtype=ID_TYPES
)

images = pd.read_csv(
    IMAGE_FILE,
    dtype={"Object_ID": str}
)

for df in [galaxies, physical, images]:
    df.columns = df.columns.str.strip()
    df["Object_ID"] = df["Object_ID"].str.strip()

print("Galaxy records:", len(galaxies))
print("Physical property records:", len(physical))
print("Image manifest records:", len(images))

# ==========================================
# 3. VALIDATE GALAXY IDs
# ==========================================

for name, df in [
    ("Galaxy catalog", galaxies),
    ("Physical catalog", physical)
]:
    if df["Object_ID"].isna().any():
        raise ValueError(f"Missing Object_ID in {name}")

    if df["Object_ID"].duplicated().any():
        raise ValueError(f"Duplicate Object_ID in {name}")

if set(galaxies["Object_ID"]) != set(physical["Object_ID"]):
    raise ValueError("Galaxy and physical catalog IDs do not match.")

# ==========================================
# 4. MERGE PHYSICAL PROPERTIES
# ==========================================

new_columns = [
    col for col in physical.columns
    if col not in galaxies.columns
]

merged = galaxies.merge(
    physical[["Object_ID"] + new_columns],
    on="Object_ID",
    how="left",
    validate="one_to_one"
)

print("\nAdded physical columns:", len(new_columns))

# ==========================================
# 5. VERIFY SPECTROSCOPIC REDSHIFT
# ==========================================

if "Redshift_New" in merged.columns:

    difference = (
        merged["Redshift"] - merged["Redshift_New"]
    ).abs()

    mismatched = (
        (difference > 0.000001)
        | merged["Redshift_New"].isna()
    ).sum()

    print("Redshift mismatches:", mismatched)

    if mismatched > 0:
        raise ValueError(
            "Recovered spectroscopic redshifts do not match."
        )

    merged = merged.drop(columns=["Redshift_New"])

if "Redshift_Error_New" in merged.columns:

    difference = (
        merged["Redshift_Error"]
        - merged["Redshift_Error_New"]
    ).abs()

    mismatched = (
        (difference > 0.000001)
        | merged["Redshift_Error_New"].isna()
    ).sum()

    print("Redshift error mismatches:", mismatched)

    if mismatched > 0:
        raise ValueError("Redshift errors do not match.")

    merged = merged.drop(columns=["Redshift_Error_New"])

# ==========================================
# 6. MERGE IMAGE INFORMATION
# ==========================================

images = images.drop_duplicates(
    subset="Object_ID",
    keep="last"
).copy()

images = images[
    ["Object_ID", "Filename", "Status"]
].rename(columns={
    "Filename": "Image_Filename",
    "Status": "Image_Status"
})

def image_exists(row):

    if row["Image_Status"] != "success":
        return False

    if pd.isna(row["Image_Filename"]):
        return False

    path = DATA_DIR / "galaxy_images" / row["Image_Filename"]

    return path.is_file() and path.stat().st_size > 0

images["Image_Available"] = images.apply(
    image_exists,
    axis=1
)

images["Image_Path"] = images.apply(
    lambda row: (
        "galaxy_images/" + row["Image_Filename"]
        if row["Image_Available"]
        else None
    ),
    axis=1
)

merged = merged.merge(
    images,
    on="Object_ID",
    how="left",
    validate="one_to_one"
)

merged["Image_Available"] = (
    merged["Image_Available"].eq(True)
)

# ==========================================
# 7. FINAL VALIDATION
# ==========================================

if len(merged) != len(galaxies):
    raise ValueError("Galaxy count changed during merge.")

if merged["Object_ID"].duplicated().any():
    raise ValueError("Duplicate galaxies in final catalog.")

# ==========================================
# 8. DATA COVERAGE SUMMARY
# ==========================================

summary = pd.DataFrame({
    "Parameter": merged.columns,
    "Valid": merged.notna().sum().values,
    "Missing": merged.isna().sum().values,
    "Coverage_Percent": (
        merged.notna().mean().values * 100
    ).round(2)
})

# ==========================================
# 9. SAVE FINAL CATALOG
# ==========================================

merged.to_csv(OUTPUT_FILE, index=False)

summary.to_csv(SUMMARY_FILE, index=False)

# ==========================================
# 10. FINAL RESULTS
# ==========================================

print("\n========== MASTER CATALOG ==========")

print("Total galaxies:", len(merged))
print("Total columns:", len(merged.columns))
print("Unique galaxies:", merged["Object_ID"].nunique())
print("Available images:", merged["Image_Available"].sum())

print("\n========== DATA COVERAGE ==========")

print(summary.to_string(index=False))

print("\nMaster catalog saved to:")
print(OUTPUT_FILE)

print("\nSummary saved to:")
print(SUMMARY_FILE)

print("\nDATA INTEGRATION COMPLETE")
