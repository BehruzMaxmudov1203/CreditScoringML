"""Probability diagnostics, operating points, and held-out uncertainty."""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
import pandas as pd
from sklearn.metrics import (
    auc, average_precision_score, brier_score_loss, confusion_matrix, f1_score, fbeta_score,
    log_loss, precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

Probabilities = NDArray[np.float64]


def probability_metrics(y: pd.Series, p: Probabilities) -> dict[str, float]:
    """Compute ranking and probability scores for binary outcomes."""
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
    """Maximize validation F-beta and break ties with the highest threshold."""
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
) -> dict[str, float | int | list[list[int]]]:
    """Report alert performance with default as the positive class."""
    predicted = p >= threshold
    matrix = confusion_matrix(y, predicted, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "threshold": threshold,
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
        "f_beta": float(fbeta_score(y, predicted, beta=beta, zero_division=0)),
        "false_positive_rate": fp / (tn + fp),
        "false_negative_rate": fn / (fn + tp),
        "alerts": fp + tp,
        "confusion_matrix": matrix.tolist(),
    }


def bootstrap_intervals(
    y: pd.Series, p: Probabilities, repeats: int, seed: int
) -> dict[str, list[float]]:
    """Estimate conditional 95% CIs by resampling each test class separately."""
    rng = np.random.default_rng(seed)
    target = y.to_numpy()
    negatives = np.flatnonzero(target == 0)
    positives = np.flatnonzero(target == 1)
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
