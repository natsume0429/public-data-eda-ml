"""Exploratory analysis of the public Wine dataset.

Usage:
    python -m src.eda [--data data/wine.csv] [--outdir outputs]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.load_data import TARGET

CLASS_COLORS = {"class_0": "#4e79a7", "class_1": "#f28e2b", "class_2": "#59a14f"}


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != TARGET]


def class_balance(df: pd.DataFrame) -> pd.Series:
    return df[TARGET].value_counts().sort_index()


def class_feature_means(df: pd.DataFrame) -> pd.DataFrame:
    """Mean of each feature within each cultivar class."""
    return df.groupby(TARGET)[feature_columns(df)].mean().T


def top_correlated_pairs(df: pd.DataFrame, n: int = 5) -> pd.DataFrame:
    """Strongest absolute Pearson correlations between feature pairs."""
    corr = df[feature_columns(df)].corr()
    pairs = []
    cols = list(corr.columns)
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            pairs.append(
                {"feature_a": cols[i], "feature_b": cols[j], "correlation": corr.iloc[i, j]}
            )
    frame = pd.DataFrame(pairs)
    return frame.reindex(frame["correlation"].abs().sort_values(ascending=False).index).head(n)


def _save(fig: plt.Figure, path: Path) -> None:
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def chart_class_balance(df: pd.DataFrame, outdir: Path) -> None:
    balance = class_balance(df)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(balance.index, balance.to_numpy(),
           color=[CLASS_COLORS[c] for c in balance.index])
    for i, value in enumerate(balance.to_numpy()):
        ax.text(i, value + 1, str(value), ha="center")
    ax.set_ylabel("Samples")
    ax.set_title("Wine samples by cultivar class")
    _save(fig, outdir / "class_balance.png")


def chart_correlation_heatmap(df: pd.DataFrame, outdir: Path) -> None:
    corr = df[feature_columns(df)].corr()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    image = ax.imshow(corr.to_numpy(), vmin=-1, vmax=1, cmap="RdBu_r")
    short = [c.replace("_", "\n") for c in corr.columns]
    ax.set_xticks(range(len(corr)), short, rotation=45, ha="left", fontsize=8)
    ax.set_yticks(range(len(corr)), short, fontsize=8)
    for i in range(len(corr)):
        for j in range(len(corr)):
            value = corr.iloc[i, j]
            if abs(value) >= 0.7 and i != j:
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(value) > 0.85 else "black")
    ax.set_title("Feature correlations (Pearson)")
    fig.colorbar(image, ax=ax, label="Correlation")
    _save(fig, outdir / "correlation_heatmap.png")


def chart_scatter(df: pd.DataFrame, outdir: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 4.6))
    for label, sub in df.groupby(TARGET):
        ax.scatter(sub["flavanoids"], sub["color_intensity"], label=label,
                   color=CLASS_COLORS[label], alpha=0.75, edgecolors="white", linewidths=0.5)
    ax.set_xlabel("Flavanoids")
    ax.set_ylabel("Colour intensity")
    ax.set_title("Cultivar separation: flavanoids vs colour intensity")
    ax.legend(title="Cultivar")
    _save(fig, outdir / "scatter_flavanoids_color.png")


def chart_standardised_boxplots(df: pd.DataFrame, outdir: Path) -> None:
    features = feature_columns(df)
    z = (df[features] - df[features].mean()) / df[features].std()
    fig, ax = plt.subplots(figsize=(10, 4.8))
    ax.boxplot([z[c] for c in features], tick_labels=[c.replace("_", "\n") for c in features],
               showfliers=False)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_ylabel("Standardised value (z-score)")
    ax.set_title("Feature distributions after standardisation")
    _save(fig, outdir / "feature_distributions.png")


def write_summary(df: pd.DataFrame, outdir: Path) -> Path:
    balance = class_balance(df)
    means = class_feature_means(df)
    pairs = top_correlated_pairs(df)
    describe = df[feature_columns(df)].describe().T

    lines = [
        "# EDA summary (Wine dataset)",
        "",
        "Source: UCI Wine recognition dataset via `sklearn.datasets.load_wine`",
        "(bundled with scikit-learn, loaded offline).",
        "",
        f"Rows: {len(df)}; features: {len(feature_columns(df))}; "
        f"missing values: {int(df.isna().sum().sum())}; "
        f"duplicated rows: {int(df.duplicated().sum())}.",
        "",
        "## Class balance",
        "",
        "| Cultivar | Samples | Share |",
        "| --- | ---: | ---: |",
    ]
    for label, count in balance.items():
        lines.append(f"| {label} | {count} | {count / len(df):.3f} |")
    lines += [
        "",
        "## Feature means by cultivar",
        "",
        "| Feature | " + " | ".join(means.columns) + " | Overall mean | Overall std |",
        "| --- | " + " | ".join(["---:"] * (len(means.columns) + 2)) + " |",
    ]
    for feature in means.index:
        cells = " | ".join(f"{means.loc[feature, c]:.2f}" for c in means.columns)
        lines.append(
            f"| {feature} | {cells} | {describe.loc[feature, 'mean']:.2f} | "
            f"{describe.loc[feature, 'std']:.2f} |"
        )
    lines += [
        "",
        "## Strongest feature correlations",
        "",
        "| Feature A | Feature B | Pearson r |",
        "| --- | --- | ---: |",
    ]
    for _, row in pairs.iterrows():
        lines.append(f"| {row['feature_a']} | {row['feature_b']} | {row['correlation']:.3f} |")
    lines += [
        "",
        "Scale note: feature magnitudes differ by orders of magnitude "
        "(e.g. proline in the hundreds vs hue near 1), so distance- and "
        "margin-based models need standardisation inside the pipeline.",
    ]
    path = outdir / "eda_summary.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    return path


def run_eda(df: pd.DataFrame, outdir: Path) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    chart_class_balance(df, outdir)
    chart_correlation_heatmap(df, outdir)
    chart_scatter(df, outdir)
    chart_standardised_boxplots(df, outdir)
    write_summary(df, outdir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/wine.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    run_eda(pd.read_csv(args.data), args.outdir)


if __name__ == "__main__":
    main()
