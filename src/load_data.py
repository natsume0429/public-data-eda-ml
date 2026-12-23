"""Load the public Wine dataset bundled with scikit-learn.

Source: the Wine recognition dataset from the UCI Machine Learning
Repository (Forina et al.), distributed offline inside scikit-learn as
``sklearn.datasets.load_wine`` — no download is needed and no network
access is used. The 178 samples are chemical analyses of wines from
three cultivars (class_0, class_1, class_2) grown in the same region
of Italy, with 13 numeric features.

Usage:
    python -m src.load_data [--out data/wine.csv]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
from sklearn.datasets import load_wine

TARGET = "cultivar"

DATA_DICTIONARY = {
    "alcohol": "Alcohol content (% by volume).",
    "malic_acid": "Malic acid concentration.",
    "ash": "Ash content.",
    "alcalinity_of_ash": "Alcalinity of ash.",
    "magnesium": "Magnesium concentration.",
    "total_phenols": "Total phenols.",
    "flavanoids": "Flavanoids (phenolic compounds).",
    "nonflavanoid_phenols": "Non-flavanoid phenols.",
    "proanthocyanins": "Proanthocyanins.",
    "color_intensity": "Colour intensity.",
    "hue": "Hue.",
    "od280/od315_of_diluted_wines": "OD280/OD315 ratio of diluted wines (protein concentration proxy).",
    "proline": "Proline concentration.",
    TARGET: "Target: wine cultivar class (class_0, class_1, or class_2).",
}


def load_wine_frame() -> pd.DataFrame:
    """Return the Wine dataset as a DataFrame with a labelled target."""
    bunch = load_wine()
    df = pd.DataFrame(bunch.data, columns=bunch.feature_names)
    df[TARGET] = [bunch.target_names[i] for i in bunch.target]
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data/wine.csv"))
    args = parser.parse_args()

    df = load_wine_frame()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)
    print(f"Wrote {len(df)} rows x {len(df.columns)} columns to {args.out}")
    print(df[TARGET].value_counts().to_string())


if __name__ == "__main__":
    main()
