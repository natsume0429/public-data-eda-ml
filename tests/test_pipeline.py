"""Tests for Wine data loading, EDA helpers, and model training."""

import numpy as np
import pandas as pd
import pytest

from src.eda import class_balance, class_feature_means, feature_columns, top_correlated_pairs
from src.load_data import DATA_DICTIONARY, TARGET, load_wine_frame
from src.train_model import build_models, train_and_evaluate


@pytest.fixture(scope="module")
def wine() -> pd.DataFrame:
    return load_wine_frame()


def test_shape_columns_and_classes(wine):
    assert wine.shape == (178, 14)
    assert set(wine.columns) == set(DATA_DICTIONARY)
    assert set(wine[TARGET].unique()) == {"class_0", "class_1", "class_2"}
    assert wine.isna().sum().sum() == 0


def test_class_balance_sums_to_total(wine):
    balance = class_balance(wine)
    assert balance.sum() == len(wine)
    assert (balance > 0).all()


def test_eda_helpers(wine):
    means = class_feature_means(wine)
    assert means.shape == (13, 3)
    pairs = top_correlated_pairs(wine, n=5)
    assert len(pairs) == 5
    assert pairs["correlation"].abs().between(0, 1).all()
    # Sorted by absolute correlation, descending.
    assert pairs["correlation"].abs().is_monotonic_decreasing


def test_features_exclude_target(wine):
    assert TARGET not in feature_columns(wine)
    assert len(feature_columns(wine)) == 13


def test_models_train_and_report_metrics(wine):
    metrics, fitted = train_and_evaluate(wine, seed=42)
    assert set(fitted) == {
        "logistic_regression",
        "svm_rbf",
        "random_forest",
        "gradient_boosting",
    }
    assert metrics["n_train"] + metrics["n_test"] == len(wine)
    for name, pipeline in fitted.items():
        values = metrics["models"][name]
        for key in ["cv_macro_f1_mean", "holdout_accuracy", "holdout_macro_f1"]:
            assert 0.0 <= values[key] <= 1.0
        proba = pipeline.predict_proba(wine[feature_columns(wine)].head(10))
        assert proba.shape == (10, 3)
        assert np.allclose(proba.sum(axis=1), 1.0)
    # Wine cultivars are well separated; every model should beat chance by far.
    assert metrics["models"][metrics["best_by_cv_macro_f1"]]["cv_macro_f1_mean"] > 0.9
    matrix = np.array(metrics["best_model_confusion_matrix"]["matrix"])
    assert matrix.sum() == metrics["n_test"]


def test_build_models_returns_unfitted_pipelines_with_scaler():
    models = build_models()
    assert len(models) == 4
    for pipeline in models.values():
        assert "scaler" in pipeline.named_steps
        assert "model" in pipeline.named_steps
