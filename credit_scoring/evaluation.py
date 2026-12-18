"""Probability diagnostics, operating points, and held-out uncertainty.

Default (label 1) is always the positive class. An alert is a probability at
least as large as the threshold.
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from sklearn.metrics import (
    auc, average_precision_score, brier_score_loss, confusion_matrix, f1_score, fbeta_score,
    log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

Probabilities = NDArray[np.float64]


def check_probabilities(y: pd.Series, p: Probabilities) -> None:
    """Require binary 0/1 outcomes and one finite probability in [0, 1] per outcome."""
    values = np.asarray(p)
    if values.ndim != 1 or len(values) != len(y) or len(values) == 0:
        raise ValueError(f"Expected {len(y)} probabilities in a nonempty 1-D array; got shape {values.shape}")
    if not np.isfinite(values).all() or values.min() < 0 or values.max() > 1:
        raise ValueError("Probabilities must be finite and between 0 and 1")
    if not pd.Series(y).isin([0, 1]).all():
        raise ValueError("Outcomes must be coded 0 (no default) or 1 (default)")


def probability_metrics(y: pd.Series, p: Probabilities) -> dict[str, float]:
    """Compute ranking and probability scores for binary outcomes.

    Ranking metrics (ROC-AUC, AP, PR-AUC) need both classes. For reference, a
    constant score has ROC-AUC 0.5 and AP equal to the positive-class prevalence.
    """
    check_probabilities(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(auc(recall, precision)),
        "average_precision": float(average_precision_score(y, p)),
        "brier_score": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
        "mean_probability": float(p.mean()),
    }


def choose_threshold(y: pd.Series, p: Probabilities, beta: float) -> float:
    """Maximize F-beta on the given (validation) labels; ties go to the highest threshold.

    The returned threshold is one of the observed scores. Call this only on
    development data: selecting a threshold on the test split would bias the
    reported test performance.
    """
    check_probabilities(y, p)
    if not np.any(np.asarray(y) == 1):
        raise ValueError("Threshold selection needs at least one default in the labels")
    precision, recall, thresholds = precision_recall_curve(y, p, pos_label=1)
    precision, recall = precision[:-1], recall[:-1]
    denominator = beta**2 * precision + recall
    scores = np.divide(
        (1 + beta**2) * precision * recall, denominator,
        out=np.zeros_like(denominator), where=denominator > 0,
    )
    return float(thresholds[np.flatnonzero(scores == scores.max())[-1]])


def operating_point(
    y: pd.Series, p: Probabilities, threshold: float, beta: float
) -> dict[str, float | int | None | list[list[int]]]:
    """Report alert performance with default as the positive class.

    Rates whose denominator is zero (for example the false positive rate of a
    slice without nondefaults) are reported as None rather than raising.
    """
    check_probabilities(y, p)
    predicted = p >= threshold
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "threshold": threshold,
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "f_beta": float(fbeta_score(y, predicted, beta=beta, zero_division=0)),
        "false_positive_rate": fp / (tn + fp) if tn + fp else None,
        "false_negative_rate": fn / (fn + tp) if fn + tp else None,
        "alerts": fp + tp,
        "confusion_matrix": matrix.tolist(),
    }


def bootstrap_intervals(
    y: pd.Series, p: Probabilities, repeats: int, seed: int
) -> dict[str, list[float]]:
    """Estimate 95% percentile intervals by resampling each class separately.

    Resampling within class keeps the observed class counts fixed, so the
    intervals describe sampling variability of the evaluation rows for this one
    fitted model. They do not include variability from refitting the model or
    from drawing a different split.
    """
    check_probabilities(y, p)
    rng = np.random.default_rng(seed)
    target = np.asarray(y)
    negatives = np.flatnonzero(target == 0)
    positives = np.flatnonzero(target == 1)
    if negatives.size == 0 or positives.size == 0:
        raise ValueError("Bootstrap intervals for ranking metrics need both classes")
    metrics: dict[str, Callable[..., float]] = {
        "roc_auc": roc_auc_score, "average_precision": average_precision_score
    }
    values: dict[str, list[float]] = {name: [] for name in metrics}
    for _ in range(repeats):
        sample = np.concatenate([
            rng.choice(negatives, size=negatives.size),
            rng.choice(positives, size=positives.size),
        ])
        for name, score in metrics.items():
            values[name].append(score(target[sample], p[sample]))
    return {name: np.quantile(scores, [0.025, 0.975]).tolist() for name, scores in values.items()}
