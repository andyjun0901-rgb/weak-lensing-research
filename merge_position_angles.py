
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# 1. PATHS
# ==========================================

ROOT = Path(__file__).resolve().parent.parent

PREPARED = (
    ROOT / "data_collection" / "data" /
    "processed" / "sdss_dr20_prepared.csv"
)

ANGLES = (
    ROOT / "data_collection" / "data" /
    "processed" / "sdss_dr20_position_angles.csv"
)

OUTPUT = (
    ROOT / "data_collection" / "data" /
    "processed" / "sdss_dr20_galsim_input.csv"
)

REPORT = (
    ROOT / "data_collection" / "data" /
    "processed" / "position_angle_report.txt"
)

# ==========================================
# 2. LOAD FILES
# ==========================================

print("Loading prepared catalog...", flush=True)

galaxies = pd.read_csv(
    PREPARED,
    dtype={"Object_ID": str}
)

print("Loading position angles...", flush=True)

angles = pd.read_csv(
    ANGLES,
    dtype={"objID": str}
)

# ==========================================
# 3. VALIDATE COLUMNS
# ==========================================

required_galaxy = ["Object_ID"]

required_angle = ["objID", "expPhi_r"]

for col in required_galaxy:
    if col not in galaxies.columns:
        raise ValueError(f"Missing column: {col}")

for col in required_angle:
    if col not in angles.columns:
        raise ValueError(f"Missing angle column: {col}")

# ==========================================
# 4. VALIDATE IDS
# ==========================================

if galaxies["Object_ID"].isna().any():
    raise ValueError("Missing galaxy IDs in prepared catalog")

if angles["objID"].isna().any():
    raise ValueError("Missing IDs in angle catalog")

if galaxies["Object_ID"].duplicated().any():
    raise ValueError("Duplicate IDs in prepared catalog")

if angles["objID"].duplicated().any():
    raise ValueError(
        "Duplicate IDs in angle catalog. "
        "Resolve duplicates before merging."
    )

# ==========================================
# 5. VALIDATE ANGLES
# ==========================================

angles["expPhi_r"] = pd.to_numeric(
    angles["expPhi_r"],
    errors="coerce"
)

angles["expPhi_r"] = angles["expPhi_r"].replace(
    [np.inf, -np.inf],
    np.nan
)

# SDSS position angles are expected in degrees.
valid_angle = (
    angles["expPhi_r"].notna()
    & (angles["expPhi_r"] >= 0)
    & (angles["expPhi_r"] < 180)
)

invalid_angles = int((~valid_angle).sum())

angles = angles.loc[
    valid_angle,
    ["objID", "expPhi_r"]
].copy()


# ==========================================
# 6. MERGE BY OBJECT ID
# ==========================================

print("Merging by Object ID...", flush=True)

# Remove the old empty Position_Angle column
if "Position_Angle" in galaxies.columns:
    galaxies = galaxies.drop(
        columns=["Position_Angle"]
    )

result = galaxies.merge(
    angles,
    left_on="Object_ID",
    right_on="objID",
    how="left",
    validate="one_to_one",
    indicator=True
)

result = result.drop(columns=["objID"])

matched = int(
    (result["_merge"] == "both").sum()
)

unmatched = int(
    (result["_merge"] == "left_only").sum()
)

result = result.drop(columns=["_merge"])

result = result.rename(
    columns={"expPhi_r": "Position_Angle"}
)


# ==========================================
# 7. FINAL VALIDATION
# ==========================================

if len(result) != len(galaxies):
    raise RuntimeError("Unexpected change in row count")

if result["Object_ID"].duplicated().any():
    raise RuntimeError("Duplicate IDs after merge")

if result["Position_Angle"].notna().sum() != matched:
    raise RuntimeError("Position angle count mismatch")

# ==========================================
# 8. SAVE
# ==========================================

result.to_csv(
    OUTPUT,
    index=False
)

# ==========================================
# 9. REPORT
# ==========================================

match_rate = matched / len(galaxies) * 100

report = f"""
POSITION ANGLE MERGE REPORT

Original galaxies: {len(galaxies)}
Angle records loaded: {len(angles)}
Matched galaxies: {matched}
Unmatched galaxies: {unmatched}
Invalid angle records removed: {invalid_angles}

Match rate: {match_rate:.2f}%

Output rows: {len(result)}
Output file: {OUTPUT}
"""

REPORT.write_text(report, encoding="utf-8")

print(report)
print("MERGE COMPLETED")
