"""Headless evaluation figures for the experiment report."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay

from .evaluation import Probabilities, operating_point

BLUE = "#2350A4"
ORANGE = "#9C4128"


def plot_evaluation(
    output: Path, y: pd.Series, probabilities: dict[str, Probabilities], selected: str,
    threshold: float, beta: float,
) -> None:
    """Plot holdout ranking, calibration, and decisions at the validation threshold."""
    chosen = probabilities[selected]
    unselected = next(name for name in probabilities if name != selected)
    fig, axes = plt.subplots(2, 2, figsize=(10.3, 8.2), layout="constrained")
    roc, pr, calibration, confusion = axes.flat
    RocCurveDisplay.from_predictions(
        y, chosen, ax=roc, name="Selected model", curve_kwargs={"color": BLUE}
    )
    roc.plot([0, 1], [0, 1], "--", color="0.55", linewidth=1)
    roc.set_title("ROC curve")
    PrecisionRecallDisplay.from_predictions(
        y, chosen, ax=pr, name="Selected model", curve_kwargs={"color": BLUE}
    )
    pr.axhline(y.mean(), linestyle="--", color="0.55", linewidth=1, label="Class prevalence")
    pr.legend(loc="upper right")
    pr.set_title("Precision–recall curve")
    for name, color in [(selected, BLUE), (unselected, ORANGE)]:
        observed, estimated = calibration_curve(y, probabilities[name], n_bins=10, strategy="quantile")
        calibration.plot(estimated, observed, "o-", label=name.capitalize(), color=color)
    limit = max(calibration.get_xlim()[1], calibration.get_ylim()[1])
    calibration.plot([0, limit], [0, limit], "--", color="0.55", linewidth=1)
    calibration.set(xlim=(0, limit), ylim=(0, limit), xlabel="Mean predicted probability",
                    ylabel="Observed default rate", title="Calibration (10 quantile bins)")
    calibration.legend()
    ConfusionMatrixDisplay(
        confusion_matrix=np.asarray(operating_point(y, chosen, threshold, beta)["confusion_matrix"]),
        display_labels=["No default", "Default"],
    ).plot(ax=confusion, colorbar=False, cmap="Blues", values_format="d")
    confusion.set_title(f"Confusion matrix at threshold {threshold:.4f}")
    fig.suptitle("Credit default prediction on the held-out test set", fontsize=15)
    fig.savefig(output / "evaluation.png", dpi=140)
    plt.close(fig)


def plot_importance(output: Path, importance: pd.DataFrame) -> None:
    """Plot the change in average precision caused by shuffling each input."""
    ordered = importance.sort_values("mean_ap_decrease")
    fig, ax = plt.subplots(figsize=(8.2, 3.9), layout="constrained")
    ax.barh(
        ordered["feature"].str.replace("_", " "),
        ordered["mean_ap_decrease"], xerr=ordered["std_ap_decrease"],
        color=BLUE, ecolor="0.35", capsize=3,
    )
    ax.axvline(0, color="0.35", linewidth=0.8)
    ax.set(xlabel="Decrease in validation average precision (mean ± repeat SD)",
           title="Permutation importance for the selected model")
    fig.savefig(output / "permutation_importance.png", dpi=140)
    plt.close(fig)
