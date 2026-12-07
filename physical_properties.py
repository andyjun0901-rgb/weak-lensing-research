
import pandas as pd
from astroquery.sdss import SDSS
from pathlib import Path
import time
import io

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"

INPUT_FILE = DATA_DIR / "sdss_dr19_galaxies_with_specid.csv"
OUTPUT_FILE = DATA_DIR / "sdss_dr19_galaxies_complete.csv"
CHECKPOINT_FILE = DATA_DIR / "physical_properties_checkpoint.csv"

CHUNK_SIZE = 50
MAX_RETRIES = 3

# --------------------------------------------------
# 1. Load original dataset
# --------------------------------------------------

original = pd.read_csv(
    INPUT_FILE,
    dtype={"Object_ID": str, "SpecObjID": str}
)

original["SpecObjID"] = original["SpecObjID"].str.strip()

ids = original["SpecObjID"].dropna().unique().tolist()

print("Original galaxies:", len(original))
print("Available SpecObjIDs:", len(ids))


# --------------------------------------------------
# 2. Load previously successful batches
# --------------------------------------------------

if CHECKPOINT_FILE.exists():
    result = pd.read_csv(
        CHECKPOINT_FILE,
        dtype={"SpecObjID": str}
    )

    completed_ids = set(result["SpecObjID"].dropna())

    print("Previously retrieved:", len(completed_ids))

else:
    result = pd.DataFrame()
    completed_ids = set()


# --------------------------------------------------
# 3. Retrieve remaining galaxies
# --------------------------------------------------

for start in range(0, len(ids), CHUNK_SIZE):

    chunk = ids[start:start + CHUNK_SIZE]

    # Skip IDs already successfully retrieved
    remaining = [
        x for x in chunk if x not in completed_ids
    ]

    if not remaining:
        continue

    id_list = ", ".join(remaining)

    query = f"""
    SELECT
        s.specObjID AS SpecObjID,

        m.logMass AS Stellar_Mass_FSPS,
        m.logMass_err AS Stellar_Mass_Error,

        m.metallicity AS Stellar_Metallicity,
        m.metallicity_mean AS Stellar_Metallicity_Mean,
        m.metallicity_err AS Stellar_Metallicity_Error,

        m.ssfr AS Specific_SFR,
        m.ssfr_mean AS Specific_SFR_Mean,
        m.ssfr_min AS Specific_SFR_Min,
        m.ssfr_max AS Specific_SFR_Max,

        g.lgm_tot_p50 AS Stellar_Mass_MPAJHU,
        g.sfr_tot_p50 AS SFR,
        g.oh_p50 AS Gas_Metallicity,
        g.bptclass AS BPT_Class

    FROM SpecObj AS s

    LEFT JOIN stellarMassFSPSGranWideDust AS m
        ON s.specObjID = m.specObjID

    LEFT JOIN galSpecExtra AS g
        ON s.specObjID = g.specObjID

    WHERE s.specObjID IN ({id_list})
    """

    batch_result = None

    for attempt in range(1, MAX_RETRIES + 1):

        try:
            print(
                f"Querying batch {start + 1}-"
                f"{start + len(chunk)} / {len(ids)} "
                f"(attempt {attempt})"
            )

            response = SDSS.query_sql_async(
                query,
                data_release=19,
                timeout=120,
                cache=False
            )

            response.raise_for_status()

            # Read CSV directly with pandas.
            # Preserve large IDs as strings.
            batch_result = pd.read_csv(
                io.StringIO(response.text),
                dtype={"SpecObjID": str},
                comment="#"
            )

            if "SpecObjID" not in batch_result.columns:
                raise ValueError("SpecObjID missing from response.")

            batch_result["SpecObjID"] = (
                batch_result["SpecObjID"].str.strip()
            )

            if batch_result["SpecObjID"].duplicated().any():
                raise ValueError("Duplicate SpecObjIDs in response.")

            break

        except Exception as e:

            print(f"Batch failed: {e}")

            if attempt == MAX_RETRIES:
                raise RuntimeError(
                    f"Could not retrieve batch "
                    f"{start + 1}-{start + len(chunk)}. "
                    "Successful batches have been saved."
                ) from e

            time.sleep(2 * attempt)

    # Save successful batch immediately
    if batch_result is not None:

        if result.empty:
            result = batch_result.copy()
        else:
            result = pd.concat(
                [result, batch_result],
                ignore_index=True
            )

        result["SpecObjID"] = result["SpecObjID"].astype(str)

        result.to_csv(CHECKPOINT_FILE, index=False)

        completed_ids.update(
            batch_result["SpecObjID"].dropna()
        )

    time.sleep(0.5)


# --------------------------------------------------
# 4. Clean missing values
# --------------------------------------------------

numeric_columns = [
    "Stellar_Mass_FSPS",
    "Stellar_Mass_Error",
    "Stellar_Metallicity",
    "Stellar_Metallicity_Mean",
    "Stellar_Metallicity_Error",
    "Specific_SFR",
    "Specific_SFR_Mean",
    "Specific_SFR_Min",
    "Specific_SFR_Max",
    "Stellar_Mass_MPAJHU",
    "SFR",
    "Gas_Metallicity"
]

for col in numeric_columns:

    result[col] = pd.to_numeric(
        result[col],
        errors="coerce"
    )

    result.loc[
        result[col] <= -9999,
        col
    ] = float("nan")


# Known Specific SFR sentinel
result.loc[
    result["Specific_SFR"] == -33,
    "Specific_SFR"
] = float("nan")


# --------------------------------------------------
# 5. Merge with original dataset
# --------------------------------------------------

result["SpecObjID"] = result["SpecObjID"].astype(str)

if result["SpecObjID"].duplicated().any():
    raise ValueError("Duplicate SpecObjIDs before merge.")

merged = original.merge(
    result,
    on="SpecObjID",
    how="left",
    validate="many_to_one"
)


# --------------------------------------------------
# 6. Save final dataset
# --------------------------------------------------

merged.to_csv(
    OUTPUT_FILE,
    index=False
)


# --------------------------------------------------
# 7. Print results
# --------------------------------------------------

print("\n========== FINAL RESULTS ==========")

print("Original rows:", len(original))
print("Final rows:", len(merged))
print("Retrieved records:", len(result))

for col in numeric_columns:

    valid = merged[col].notna().sum()
    missing = merged[col].isna().sum()

    print(f"\n{col}")
    print("Valid:", valid)
    print("Missing:", missing)
    print(
        f"Coverage: {valid / len(merged) * 100:.1f}%"
    )

print("\n========== SUMMARY STATISTICS ==========")
print(merged[numeric_columns].describe().T)

print("\nSaved to:", OUTPUT_FILE)
print("Checkpoint:", CHECKPOINT_FILE)
