"""Fold-local preprocessing and model comparison."""

import logging
from typing import Any

import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .data import CATEGORICAL, NUMERIC, validate_features

logger = logging.getLogger(__name__)


def make_pipeline(classifier: ClassifierMixin) -> Pipeline:
    """Build a pipeline that validates, imputes, scales, and encodes raw inputs."""
    numbers = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    categories = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="__missing__")),
        ("one_hot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return Pipeline([
        ("validate", FunctionTransformer(validate_features, feature_names_out="one-to-one")),
        ("preprocess", ColumnTransformer([
            ("numeric", numbers, list(NUMERIC)),
            ("category", categories, list(CATEGORICAL)),
        ])),
        ("model", classifier),
    ])


def candidates(seed: int) -> dict[str, tuple[ClassifierMixin, dict[str, list[Any]]]]:
    """Return the fixed search space, including unweighted and balanced variants."""
    weights = {"model__class_weight": [None, "balanced"]}
    return {
        "prior_baseline": (DummyClassifier(strategy="prior"), {}),
        "logistic_regression": (
            LogisticRegression(max_iter=1_000, random_state=seed),
            {"model__C": [0.1, 1.0], **weights},
        ),
        "decision_tree": (
            DecisionTreeClassifier(min_samples_leaf=100, random_state=seed),
            {"model__max_depth": [4, 8], **weights},
        ),
        "random_forest": (
            RandomForestClassifier(
                n_estimators=100, min_samples_leaf=15, n_jobs=1, random_state=seed
            ),
            {"model__max_depth": [8, 14], **weights},
        ),
        "hist_gradient_boosting": (
            HistGradientBoostingClassifier(
                max_iter=100, learning_rate=0.1, min_samples_leaf=100,
                early_stopping=False, random_state=seed,
            ),
            {"model__max_leaf_nodes": [7, 15], **weights},
        ),
    }


def compare_models(
    X: pd.DataFrame, y: pd.Series, cv: StratifiedKFold, seed: int
) -> tuple[dict[str, GridSearchCV], pd.DataFrame]:
    """Compare candidates by mean training-fold AP and retain the fitted searches.

    Every candidate is a full pipeline, so imputation, scaling, and encoding are
    refitted inside each training fold and never see the held-out fold.
    """
    searches = {}
    rows = []
    for name, (classifier, grid) in candidates(seed).items():
        logger.info("Cross-validating %s", name)
        search = GridSearchCV(
            make_pipeline(classifier), grid, cv=cv,
            scoring={"ap": "average_precision", "roc_auc": "roc_auc"},
            refit="ap", error_score="raise", n_jobs=1,
        ).fit(X, y)
        searches[name] = search
        for index, params in enumerate(search.cv_results_["params"]):
            row = {"model": name, "is_best_in_family": index == search.best_index_, "params": params}
            for metric in ("ap", "roc_auc"):
                for stat in ("mean", "std"):
                    key = f"{stat}_test_{metric}"
                    row[key] = float(search.cv_results_[key][index])
            rows.append(row)
    return searches, pd.DataFrame(rows).sort_values("mean_test_ap", ascending=False, kind="stable")
