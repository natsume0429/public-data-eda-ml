"""Model comparison for Wine cultivar classification.

Validation design (chosen before looking at results):
- Stratified 75/25 hold-out split (seed 42). The hold-out set is touched
  once, for final reporting.
- Model selection uses stratified 5-fold cross-validation on the
  training set only, scored by macro F1.
- Standardisation lives inside each pipeline, so no information leaks
  from validation folds or the hold-out set into training.

Usage:
    python -m src.train_model [--data data/wine.csv] [--outdir outputs]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.eda import feature_columns
from src.load_data import TARGET

SEED = 42


def build_models(seed: int = SEED) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [("scaler", StandardScaler()),
             ("model", LogisticRegression(max_iter=1000))]
        ),
        "svm_rbf": Pipeline(
            [("scaler", StandardScaler()),
             ("model", CalibratedClassifierCV(SVC(kernel="rbf", random_state=seed), ensemble=False))]
        ),
        "random_forest": Pipeline(
            [("scaler", StandardScaler()),
             ("model", RandomForestClassifier(n_estimators=300, random_state=seed))]
        ),
        "gradient_boosting": Pipeline(
            [("scaler", StandardScaler()),
             ("model", GradientBoostingClassifier(random_state=seed))]
        ),
    }


def train_and_evaluate(df: pd.DataFrame, seed: int = SEED) -> tuple[dict, dict]:
    """Cross-validate on the training split, then score the hold-out set."""
    features = feature_columns(df)
    X, y = df[features], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    labels = sorted(y.unique())
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    metrics: dict = {
        "n_samples": int(len(df)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "test_class_counts": {k: int(v) for k, v in y_test.value_counts().sort_index().items()},
        "models": {},
    }
    fitted = {}
    for name, pipeline in build_models(seed).items():
        cv_result = cross_validate(
            pipeline, X_train, y_train, cv=cv,
            scoring={"macro_f1": "f1_macro", "accuracy": "accuracy"},
        )
        pipeline.fit(X_train, y_train)
        fitted[name] = pipeline
        predicted = pipeline.predict(X_test)
        proba = pipeline.predict_proba(X_test)
        metrics["models"][name] = {
            "cv_macro_f1_mean": float(cv_result["test_macro_f1"].mean()),
            "cv_macro_f1_std": float(cv_result["test_macro_f1"].std()),
            "cv_accuracy_mean": float(cv_result["test_accuracy"].mean()),
            "holdout_accuracy": float(accuracy_score(y_test, predicted)),
            "holdout_balanced_accuracy": float(balanced_accuracy_score(y_test, predicted)),
            "holdout_macro_f1": float(f1_score(y_test, predicted, average="macro")),
            "holdout_log_loss": float(log_loss(y_test, proba, labels=labels)),
        }

    metrics["best_by_cv_macro_f1"] = max(
        metrics["models"], key=lambda name: metrics["models"][name]["cv_macro_f1_mean"]
    )
    best = fitted[metrics["best_by_cv_macro_f1"]]
    metrics["best_model_confusion_matrix"] = {
        "labels": labels,
        "matrix": confusion_matrix(y_test, best.predict(X_test), labels=labels).tolist(),
    }
    importance = permutation_importance(
        best, X_test, y_test, n_repeats=20, random_state=seed, scoring="f1_macro"
    )
    metrics["best_model_permutation_importance"] = {
        feature: float(value)
        for feature, value in sorted(
            zip(features, importance.importances_mean), key=lambda pair: -pair[1]
        )
    }
    return metrics, fitted


def chart_confusion_matrix(metrics: dict, outdir: Path) -> None:
    labels = metrics["best_model_confusion_matrix"]["labels"]
    matrix = np.array(metrics["best_model_confusion_matrix"]["matrix"])
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels)
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Hold-out confusion matrix: {metrics['best_by_cv_macro_f1']}")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    fig.colorbar(image, ax=ax)
    fig.tight_layout()
    path = outdir / "confusion_matrix.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def chart_permutation_importance(metrics: dict, outdir: Path) -> None:
    importance = metrics["best_model_permutation_importance"]
    features = list(importance)[::-1]
    values = [importance[f] for f in features]
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(features, values, color="#4e79a7")
    ax.set_xlabel("Drop in hold-out macro F1 when shuffled (mean of 20 repeats)")
    ax.set_title(f"Permutation importance: {metrics['best_by_cv_macro_f1']}")
    fig.tight_layout()
    path = outdir / "permutation_importance.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def chart_model_comparison(metrics: dict, outdir: Path) -> None:
    names = list(metrics["models"])
    cv_f1 = [metrics["models"][n]["cv_macro_f1_mean"] for n in names]
    cv_std = [metrics["models"][n]["cv_macro_f1_std"] for n in names]
    holdout_f1 = [metrics["models"][n]["holdout_macro_f1"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.bar(x - 0.2, cv_f1, width=0.4, yerr=cv_std, capsize=4,
           label="CV macro F1 (train, 5-fold)", color="#4e79a7")
    ax.bar(x + 0.2, holdout_f1, width=0.4, label="Hold-out macro F1", color="#f28e2b")
    ax.set_xticks(x, [n.replace("_", "\n") for n in names])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Macro F1")
    ax.set_title("Model comparison: cross-validation vs hold-out")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    path = outdir / "model_comparison.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/wine.csv"))
    parser.add_argument("--outdir", type=Path, default=Path("outputs"))
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    metrics, _ = train_and_evaluate(df)
    args.outdir.mkdir(parents=True, exist_ok=True)
    chart_model_comparison(metrics, args.outdir)
    chart_confusion_matrix(metrics, args.outdir)
    chart_permutation_importance(metrics, args.outdir)
    path = args.outdir / "metrics.json"
    path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {path}")
    for name, values in metrics["models"].items():
        print(f"{name}: CV macro F1 {values['cv_macro_f1_mean']:.3f} "
              f"+/- {values['cv_macro_f1_std']:.3f}, "
              f"hold-out macro F1 {values['holdout_macro_f1']:.3f}")
    print(f"Best by CV: {metrics['best_by_cv_macro_f1']}")


if __name__ == "__main__":
    main()
