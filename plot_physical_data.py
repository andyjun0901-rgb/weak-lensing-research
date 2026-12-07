
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
df = pd.read_csv(
    ROOT / "data/sdss_dr19_galaxies_complete.csv"
)

columns = {
    "Stellar_Mass_FSPS": "Stellar Mass",
    "Stellar_Metallicity": "Stellar Metallicity",
    "Specific_SFR": "Specific SFR",
    "SFR": "Star Formation Rate",
    "Gas_Metallicity": "Gas Metallicity"
}

for column, title in columns.items():

    data = df[column].dropna()

    plt.figure(figsize=(8, 5))
    plt.hist(data, bins=25, edgecolor="black")

    plt.title(title)
    plt.xlabel(column)
    plt.ylabel("Number of Galaxies")

    plt.tight_layout()
    plt.savefig(
        ROOT / "data" / f"{column}_distribution.png"
    )
    plt.show()
    plt.close()

print("Distribution plots completed.")
