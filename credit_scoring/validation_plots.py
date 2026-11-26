"""Figures for the frozen-model research validation."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_calibration(output: Path, bins: pd.DataFrame) -> None:
    """Plot held-out calibration with binomial uncertainty and sparse bins."""
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.1), layout="constrained")
    colors = {"raw": "#995034", "sigmoid": "#2350A4"}
    test = bins[bins["split"] == "test"]
    for row, (scheme, title) in enumerate((
        ("fixed_probability", "Fixed probability bins"),
        ("validation_quantile", "Validation-defined quantile bins"),
    )):
        for col, score in enumerate(("raw", "sigmoid")):
            ax = axes[row, col]
            values = test[(test["score"] == score) & (test["binning"] == scheme) & (test["rows"] > 0)]
            predicted = values["mean_probability"]
            observed = values["observed_default_rate"]
            intervals = np.maximum(0, np.array([
                observed - values["observed_rate_ci_low"],
                values["observed_rate_ci_high"] - observed,
            ]))
            limit = min(1, max(predicted.max(), values["observed_rate_ci_high"].max()) * 1.10)
            ax.plot([0, limit], [0, limit], "--", color="0.55", linewidth=1, label="Perfect calibration")
            ax.errorbar(predicted, observed, yerr=intervals, fmt="none", color=colors[score], alpha=.65, capsize=3)
            for sparse, marker in ((False, "o"), (True, "x")):
                selected = values["sparse_rows"] == sparse
                if selected.any():
                    ax.scatter(predicted[selected], observed[selected], marker=marker, color=colors[score],
                               label="Fewer than 100 rows" if sparse else "Observed rate")
            ax.set(
                xlim=(0, limit), ylim=(0, limit), title=f"{score.capitalize()} scores · {title}",
                xlabel="Mean predicted probability", ylabel="Observed default fraction",
            )
            ax.legend(loc="upper left", fontsize=8)
    fig.suptitle("Reliability on the original random holdout", fontsize=15)
    fig.savefig(output / "calibration.png", dpi=140)
    plt.close(fig)


def plot_thresholds(output: Path, points: pd.DataFrame) -> None:
    """Plot the measured review workload and class counts at each threshold."""
    test = points[points["split"] == "test"]
    current = test.loc[test["reference_operating_point"], "threshold"].iloc[0]
    fig, ax = plt.subplots(figsize=(8.5, 4.3), layout="constrained")
    for metric, label, color in (
        ("alerts", "All reviews", "#272C3A"),
        ("false_positives", "Nondefaults flagged", "#995034"),
        ("true_positives", "Defaults flagged", "#2350A4"),
        ("false_negatives", "Defaults missed", "#66528D"),
    ):
        ax.plot(test["threshold"], test[metric], "o-", label=label, color=color)
    ax.axvline(current, color="0.55", linewidth=1, linestyle="--", label="Reference threshold")
    ax.set(
        xscale="log", xticks=test["threshold"],
        xticklabels=[f"{t:.4f}" if t == current else f"{t:g}" for t in test["threshold"]],
        xlabel="Probability threshold (log scale)", ylabel="Applications",
        title="Review workload on the original random holdout",
    )
    ax.minorticks_off()
    ax.legend()
    fig.savefig(output / "thresholds.png", dpi=140)
    plt.close(fig)
