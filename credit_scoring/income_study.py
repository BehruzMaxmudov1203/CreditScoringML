"""Audit frozen income-group performance and run a development-only income ablation."""

import argparse
from hashlib import file_digest, sha256
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from .artifacts import ModelArtifact, load_artifact
from .config import ExperimentConfig
from .data import FEATURES, NUMERIC, TARGET, load_dataset, source_fingerprints, split_dataset
from .evaluation import Probabilities, bootstrap_intervals, probability_metrics
from .validate import assign_bins, reference_predictions, reliability, wilson

INCOME = "annual_income"
GROUPS = (1, 2, 3, 4)
PERMUTATIONS = 16

logger = logging.getLogger(__name__)


def income_groups(X: pd.DataFrame, cuts: list[float]) -> np.ndarray:
    """Apply the original left-closed training cutoffs to income before perturbation."""
    if X[INCOME].isna().any() or len(cuts) != 3 or np.any(np.diff(cuts) <= 0):
        raise ValueError("Income quartiles require observed income and three distinct ordered cutoffs")
    return assign_bins(X[INCOME].to_numpy(), np.r_[-np.inf, cuts, np.inf]) + 1


def group_metrics(y: pd.Series, p: Probabilities, threshold: float) -> dict:
    """Compute confusion counts and Wilson intervals using explicit class denominators.

    Quantities with a zero denominator are None: rates for an absent class,
    ranking metrics when only one class is present, and F2 when there are no
    defaults and no alerts.
    """
    actual = y.to_numpy() == 1
    flagged = p >= threshold
    tp = int(np.count_nonzero(actual & flagged))
    fp = int(np.count_nonzero(~actual & flagged))
    fn = int(actual.sum()) - tp
    tn = len(y) - tp - fp - fn
    row = {"rows": len(y), "defaults": tp + fn, "alerts": tp + fp, "threshold": threshold,
           "tp": tp, "fp": fp, "tn": tn, "fn": fn}
    for name, numerator, denominator in (
        ("default_rate", tp + fn, len(y)),
        ("alert_rate", tp + fp, len(y)),
        ("fpr", fp, fp + tn),
        ("fnr", fn, tp + fn),
        ("precision", tp, tp + fp),
        ("recall", tp, tp + fn),
        ("specificity", tn, fp + tn),
    ):
        row[name] = numerator / denominator if denominator else None
        row[f"{name}_ci_low"], row[f"{name}_ci_high"] = wilson(numerator, denominator)
    if 0 < tp + fn < len(y):
        row.update(probability_metrics(y, p))
    else:
        row.update({
            "roc_auc": None, "pr_auc": None, "average_precision": None,
            "brier_score": float(np.mean((actual.astype(float) - p) ** 2)),
            "log_loss": float(log_loss(y, p, labels=[0, 1])), "mean_probability": float(p.mean()),
        })
    f2_denominator = 5 * tp + 4 * fn + fp
    row["f2"] = 5 * tp / f2_denominator if f2_denominator else None
    return row


def difference_interval(a: tuple[int, int], b: tuple[int, int]) -> tuple[float, float, float]:
    """Compare two independent proportions with the Newcombe–Wilson interval."""
    p, q = (events / rows for events, rows in (a, b))
    p_low, p_high = wilson(*a)
    q_low, q_high = wilson(*b)
    delta = p - q
    return delta, delta - np.hypot(p - p_low, q_high - q), delta + np.hypot(p_high - p, q - q_low)


def holdout_profiles(
    X: pd.DataFrame, y: pd.Series, p: Probabilities, groups: np.ndarray, threshold: float,
    training_rates: dict[int, float], config: ExperimentConfig,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Summarize nominal scores and observed features without retaining individual rows."""
    metrics, scores, features = [], [], []
    for group in GROUPS:
        mask = groups == group
        actual, probabilities = y.iloc[mask], p[mask]
        if not 0 < int(actual.sum()) < len(actual):
            raise ValueError(f"Income quartile {group} needs both defaults and nondefaults on the holdout")
        point = group_metrics(actual, probabilities, threshold)
        baseline = np.mean((actual.to_numpy() - training_rates[group])**2)
        point["training_quartile_default_rate"] = training_rates[group]
        point["quartile_baseline_brier"] = baseline
        point["quartile_brier_skill"] = 1 - point["brier_score"] / baseline
        intervals = bootstrap_intervals(actual, probabilities, config.bootstrap_repeats, config.seed + group)
        for name, (low, high) in intervals.items():
            point[f"{name}_ci_low"], point[f"{name}_ci_high"] = low, high
        metrics.append({"quartile": group, **point})

        for label in (0, 1):
            use = mask & (y.to_numpy() == label)
            subset = p[use]
            quantiles = np.quantile(subset, [.05, .25, .5, .75, .95])
            scores.append({"quartile": group, "default": label, "rows": len(subset),
                           "alerts": int((subset >= threshold).sum()),
                           "min": subset.min(), "mean": subset.mean(), "max": subset.max(),
                           **dict(zip(("p05", "p25", "p50", "p75", "p95"), quantiles))})

        slices = {"all": mask}
        if group == 4:
            slices.update({"defaults": mask & y.eq(1).to_numpy(), "nondefaults": mask & y.eq(0).to_numpy()})
        for outcome, selected in slices.items():
            frame = X.iloc[selected]
            for feature in FEATURES:
                values = frame[feature]
                row = {"quartile": group, "outcome": outcome, "feature": feature,
                       "rows": len(frame), "missing": int(values.isna().sum())}
                if feature in NUMERIC:
                    lo, mid, hi = values.quantile([.1, .5, .9])
                    features.append({**row, "p10": lo, "median": mid, "p90": hi})
                else:
                    for category, count in values.value_counts(dropna=False).items():
                        features.append({**row, "category": category, "category_rows": int(count),
                                         "category_rate": count / len(frame)})
    return pd.DataFrame(metrics), pd.DataFrame(scores), pd.DataFrame(features)


def permutation_by_group(
    X: pd.DataFrame, y: pd.Series, groups: np.ndarray, artifact: ModelArtifact, seed: int
) -> pd.DataFrame:
    """Estimate validation metric losses when each feature is shuffled within one income group."""
    rows = []
    for group in GROUPS:
        use = groups == group
        target = y.iloc[use]
        importance = permutation_importance(
            artifact.estimator, X.iloc[use], target, scoring=["average_precision", "roc_auc"],
            n_repeats=PERMUTATIONS, random_state=seed, n_jobs=1,
        )
        for name, result in importance.items():
            for index, feature in enumerate(FEATURES):
                rows.append({"quartile": group, "rows": len(target), "defaults": int(target.sum()),
                             "feature": feature, "metric": name, "mean_drop": result.importances_mean[index],
                             "permutation_sd": result.importances_std[index]})
    return pd.DataFrame(rows)


def income_masking(
    X: pd.DataFrame, y: pd.Series, p: Probabilities, groups: np.ndarray, artifact: ModelArtifact
) -> pd.DataFrame:
    """Mask income while keeping original quartile membership and other inputs."""
    masked = artifact.estimator.predict_proba(X.assign(annual_income=np.nan))[:, 1]
    threshold = artifact.threshold
    rows = []
    for group in GROUPS:
        use = groups == group
        target = y.iloc[use]
        old, new = p[use], masked[use]
        delta = new - old
        row = {"quartile": group, "rows": len(target), "defaults": int(target.sum()),
               "mean_change": delta.mean(), "mean_absolute_change": np.abs(delta).mean(),
               "mean_change_defaults": delta[target.to_numpy() == 1].mean(),
               "alerts_up": int(((old < threshold) & (new >= threshold)).sum()),
               "alerts_down": int(((old >= threshold) & (new < threshold)).sum())}
        for name, variant in (("original", old), ("masked_income", new)):
            result = group_metrics(target, variant, threshold)
            row.update({f"{name}_{key}": result[key] for key in (
                "mean_probability", "average_precision", "roc_auc", "brier_score", "alerts", "tp", "fp", "fn",
            )})
        rows.append(row)
    return pd.DataFrame(rows)


def interaction_diagnostics(X: pd.DataFrame, groups: np.ndarray, raw: Pipeline) -> pd.DataFrame:
    """Measure whether local two-input effects add on the uncalibrated decision scale."""
    income_down = X[INCOME] * .90
    base = raw.decision_function(X)
    one = raw.decision_function(X.assign(annual_income=income_down))
    results = []
    for other, increased in (
        ("loan_amount", X["loan_amount"] * 1.10),
        ("credit_utilization", (X["credit_utilization"] + .10).clip(upper=1)),
    ):
        two = raw.decision_function(X.assign(**{other: increased}))
        both = raw.decision_function(X.assign(annual_income=income_down, **{other: increased}))
        contrast = (both - two) - (one - base)
        for group in GROUPS:
            use = groups == group
            delta = contrast[use]
            results.append({"quartile": group, "paired_feature": other, "rows": int(use.sum()),
                            "mean_income_effect_at_recorded_value": (one - base)[use].mean(),
                            "mean_income_effect_at_increased_value": (both - two)[use].mean(),
                            "mean_signed_margin_interaction": delta.mean(),
                            "mean_absolute_margin_interaction": np.abs(delta).mean(),
                            "p90_absolute_margin_interaction": np.quantile(np.abs(delta), .90),
                            "nonadditive_row_fraction": (np.abs(delta) > 1e-8).mean()})
    return pd.DataFrame(results)


def income_free_pipeline(raw: Pipeline) -> Pipeline:
    """Clone the reference architecture and remove income from its column selection."""
    prototype = clone(raw)
    preprocess = prototype["preprocess"]
    preprocess.set_params(transformers=[
        (name, transform, [column for column in columns if column != INCOME])
        for name, transform, columns in preprocess.transformers
    ])
    return prototype


def ablation(
    X_train: pd.DataFrame, y_train: pd.Series, X_val: pd.DataFrame, y_val: pd.Series,
    p: Probabilities, groups: np.ndarray, raw: Pipeline, threshold: float, config: ExperimentConfig,
) -> pd.DataFrame:
    """Fit a separate seven-feature comparator and measure it on validation alone."""
    comparator = CalibratedClassifierCV(
        income_free_pipeline(raw), method="sigmoid", ensemble=False,
        cv=StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.seed),
    ).fit(X_train, y_train)
    compare = comparator.predict_proba(X_val)[:, 1]
    without_values = comparator.predict_proba(X_val.assign(annual_income=np.nan))[:, 1]
    if not np.array_equal(compare, without_values):
        raise ValueError("Ablated predictions must be invariant to income values")
    capacity = int((p >= threshold).sum())
    if not 0 < capacity < len(p):
        raise ValueError("Capacity matching requires a nonempty, nonfull reference review queue")
    # Select by score rank only and keep all ties at the boundary.
    capacity_threshold = float(np.partition(compare, len(compare) - capacity)[len(compare) - capacity])
    rows = []
    for name, variant, cutoff in (
        ("frozen_reference", p, threshold),
        ("income_removed_same_threshold", compare, threshold),
        ("income_removed_matched_capacity", compare, capacity_threshold),
    ):
        for quartile in (0, *GROUPS):
            use = groups == quartile if quartile else np.ones(len(X_val), dtype=bool)
            rows.append({"scenario": name, "quartile": quartile,
                         **group_metrics(y_val.iloc[use], variant[use], cutoff)})
    return pd.DataFrame(rows)


def plot_scores(path: Path, score: pd.DataFrame, threshold: float) -> None:
    """Plot aggregate score quantiles by observed outcome and income quartile."""
    fig, ax = plt.subplots(figsize=(8.5, 4.6), layout="constrained")
    for label, color, offset in ((0, "#516480", -.17), (1, "#A2492C", .17)):
        group = score[score["default"] == label]
        stats = [{"q1": r.p25, "med": r.p50, "q3": r.p75, "whislo": r.p05, "whishi": r.p95}
                 for r in group.itertuples()]
        ax.bxp(stats, positions=group["quartile"] + offset, widths=.28, showfliers=False,
               manage_ticks=False, patch_artist=True, boxprops={"facecolor": color, "edgecolor": color},
               medianprops={"color": "white", "linewidth": 1.5}, whiskerprops={"color": color},
               capprops={"color": color}, label="Default" if label else "Nondefault")
    ax.axhline(threshold, linestyle="--", color="#394253", label=f"Frozen threshold {threshold:.4f}")
    ax.set(title="Calibrated holdout scores by income and observed outcome",
           xlabel="Income quartile (cutoffs from training)", ylabel="Predicted default probability",
           yscale="log", xticks=GROUPS, xticklabels=[f"Q{i}" for i in GROUPS])
    ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=None))
    ax.minorticks_off()
    ax.legend()
    fig.savefig(path, dpi=145)
    plt.close(fig)


def file_hash(path: Path) -> str:
    """Fingerprint a study input without retaining its contents."""
    with path.open("rb") as file:
        return file_digest(file, "sha256").hexdigest()


def run(data_dir: Path, model: Path, reference_path: Path, prior_path: Path, output: Path) -> None:
    """Verify the original benchmark and write the separate income study."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    prior = json.loads(prior_path.read_text(encoding="utf-8"))
    fingerprints = source_fingerprints(data_dir)
    model_hash = file_hash(model)
    if (fingerprints != reference["source_sha256"] or fingerprints != prior["source_sha256"]
            or model_hash != prior["model_sha256"] or file_hash(reference_path) != prior["reference_metrics_sha256"]):
        raise ValueError("Model or sources differ from the frozen benchmark")
    artifact = load_artifact(model)
    config = ExperimentConfig(**reference["config"])
    if artifact.threshold != prior["threshold"] or list(FEATURES) != reference["features"]:
        raise ValueError("Feature schema or threshold differs from the frozen benchmark")

    logger.info("Checking frozen reference predictions and original income cutoffs")
    X, y = load_dataset(data_dir)
    if source_fingerprints(data_dir) != fingerprints:
        raise ValueError("Source files changed while loading")
    splits = split_dataset(X, y, config)
    train, y_train = splits["train"]
    val, y_val = splits["validation"]
    test, y_test = splits["test"]
    test_hash = sha256(test.index.to_numpy(dtype="<i8").tobytes()).hexdigest()
    cuts = train[INCOME].quantile([.25, .5, .75]).tolist()
    if test_hash != prior["ordered_test_customer_keys_sha256"] or cuts != prior["income_quartile_boundaries"]:
        raise ValueError("Holdout order or income boundaries differ from second-stage validation")

    group_train, group_val, group_test = (income_groups(frame, cuts) for frame in (train, val, test))
    rates = {group: float(y_train.iloc[group_train == group].mean()) for group in GROUPS}
    threshold = artifact.threshold

    with threadpool_limits(limits=1):
        predictions = reference_predictions(splits, artifact, reference)
        p_val, p_test = (predictions[name]["sigmoid"] for name in ("validation", "test"))
        quartiles, score, features = holdout_profiles(test, y_test, p_test, group_test, threshold, rates, config)
        q1, q4 = quartiles.iloc[0], quartiles.iloc[-1]
        contrasts = []
        for name, left, right in (
            ("default_rate", (int(q4.defaults), int(q4.rows)), (int(q1.defaults), int(q1.rows))),
            ("fpr", (int(q4.fp), int(q4.fp + q4.tn)), (int(q1.fp), int(q1.fp + q1.tn))),
            ("fnr", (int(q4.fn), int(q4.defaults)), (int(q1.fn), int(q1.defaults))),
        ):
            difference, low, high = difference_interval(left, right)
            contrasts.append({"contrast": "Q4 minus Q1", "metric": name, "difference": difference,
                              "ci_low": low, "ci_high": high})

        q4_edges = np.unique(np.r_[0, np.quantile(p_val[group_val == 4], [.25, .5, .75]), threshold, 1])
        q4_calibration = pd.DataFrame(reliability(y_test.iloc[group_test == 4], p_test[group_test == 4], q4_edges))
        raw = artifact.estimator.calibrated_classifiers_[0].estimator
        logger.info("Measuring feature contribution on validation")
        importance = permutation_by_group(val, y_val, group_val, artifact, config.seed)
        masking = income_masking(val, y_val, p_val, group_val, artifact)
        interactions = interaction_diagnostics(val, group_val, raw)
        logger.info("Fitting the income-excluded comparator on training rows")
        alternative = ablation(train, y_train, val, y_val, p_val, group_val, raw, threshold, config)

    legacy_path = data_dir / "merged.csv"
    legacy = pd.read_csv(legacy_path, usecols=["id", TARGET]).set_index("id")
    if not legacy.index.is_unique:
        raise ValueError("The legacy label cross-check requires unique customer keys")
    legacy_labels = legacy[TARGET].reindex(y.index)
    q4_defaults = y_test.iloc[(group_test == 4) & y_test.eq(1).to_numpy()]
    manifest = {
        "model_sha256": model_hash, "sources_sha256": fingerprints,
        "reference_metrics_sha256": file_hash(reference_path), "prior_validation_sha256": file_hash(prior_path),
        "ordered_test_customer_keys_sha256": test_hash, "income_boundaries": cuts, "threshold": threshold,
        "training_rows": len(train), "validation_rows": len(val), "holdout_rows": len(test),
        "holdout_scores_reproduced": True, "last_publication_reuses_original_model": True,
        "permutation_repeats": PERMUTATIONS, "seed": config.seed,
        "income_imputation_median": float(raw["preprocess"].named_transformers_["numeric"]["impute"].statistics_[0]),
        "legacy_merged_sha256": file_hash(legacy_path),
        "legacy_matching_labels_aligned_to_benchmark": int(legacy_labels.eq(y).sum()),
        "legacy_missing_labels_aligned_to_benchmark": int(legacy_labels.isna().sum()),
        "legacy_matching_q4_holdout_defaults": int(legacy_labels.reindex(q4_defaults.index).eq(q4_defaults).sum()),
        "benchmark_duplicate_feature_rows": int(X.duplicated().sum()),
        "alternative_scoring_split": "validation",
    }
    tables = {
        "quartiles": quartiles, "quartile_contrasts": pd.DataFrame(contrasts), "score_profiles": score,
        "feature_profiles": features, "q4_reliability": q4_calibration, "permutation": importance,
        "income_masking": masking, "interactions": interactions, "alternative": alternative,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".income-study-") as temp:
        staged = Path(temp) / "results"
        staged.mkdir()
        for name, table in tables.items():
            table.to_csv(staged / f"{name}.csv", index=False)
        (staged / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        plot_scores(staged / "score_profiles.png", score, threshold)
        staged.rename(output)


def main() -> None:
    """Run the frozen holdout diagnosis and development-only comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/reference/model.joblib"))
    parser.add_argument("--reference-metrics", type=Path, default=Path("reports/reference/metrics.json"))
    parser.add_argument("--validation-manifest", type=Path, default=Path("reports/validation/manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/income-study"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        run(args.data_dir, args.model, args.reference_metrics, args.validation_manifest, args.output_dir)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Income study failed: {error}\n")
    print(f"Saved income study to {args.output_dir}")


if __name__ == "__main__":
    main()
