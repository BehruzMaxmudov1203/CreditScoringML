"""Run second-stage diagnostics against the frozen credit scoring benchmark."""

import argparse
from dataclasses import asdict
from hashlib import file_digest, sha256
import json
import logging
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from .artifacts import ModelArtifact, load_artifact
from .config import ExperimentConfig
from .data import CATEGORICAL, FEATURES, NUMERIC, load_dataset, source_fingerprints, split_dataset
from .evaluation import Probabilities, operating_point, probability_metrics
from .validation_plots import plot_calibration, plot_thresholds

FIXED_BINS = np.array([0, .01, .02, .04, .06, .08, .10, .15, .20, .30, .50, .75, 1])
THRESHOLDS = (.02, .04, .08, .10, .15, .20, .50)
WILSON_Z = 1.959963984540054
STRESS_FRACTION = .20
MIN_BIN_ROWS = 100
MIN_GROUP_CLASS_COUNT = 20

logger = logging.getLogger(__name__)


def wilson(events: int, count: int) -> tuple[float | None, float | None]:
    """Return a 95% Wilson interval for an observed proportion."""
    if count == 0:
        return None, None
    rate = events / count
    z2 = WILSON_Z**2
    denominator = 1 + z2 / count
    center = (rate + z2 / (2 * count)) / denominator
    half = WILSON_Z * np.sqrt(rate * (1 - rate) / count + z2 / (4 * count**2)) / denominator
    return max(0.0, float(center - half)), min(1.0, float(center + half))


def assign_bins(values: Probabilities, edges: Probabilities) -> np.ndarray:
    """Assign left-closed bins, including the final edge in the last bin."""
    return np.searchsorted(edges[1:-1], values, side="right")


def reliability(y: pd.Series, p: Probabilities, edges: Probabilities) -> list[dict]:
    """Summarize calibration gaps and uncertainty for fixed probability intervals."""
    table = []
    memberships = assign_bins(p, edges)
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        mask = memberships == index
        count = int(mask.sum())
        events = int(y.to_numpy()[mask].sum())
        observed = events / count if count else None
        predicted = float(p[mask].mean()) if count else None
        low, high = wilson(events, count)
        table.append({
            "lower": lower, "upper": upper, "rows": count, "defaults": events,
            "mean_probability": predicted, "observed_default_rate": observed,
            "observed_rate_ci_low": low, "observed_rate_ci_high": high,
            "observed_minus_predicted": observed - predicted if count else None,
            "sparse_rows": count < MIN_BIN_ROWS,
        })
    return table


def calibration_diagnostics(
    outcomes: dict[str, pd.Series], predictions: dict[str, dict[str, Probabilities]], prevalence: float
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare score variants against one constant learned from training labels."""
    summary = []
    bins = []
    for name, val_p in predictions["validation"].items():
        quantiles = np.quantile(val_p, np.arange(1, 10) / 10)
        quantile_edges = np.unique(np.r_[0, quantiles, 1])
        for split, y in outcomes.items():
            p = predictions[split][name]
            constant = np.full(len(y), prevalence)
            brier_reference = float(np.mean((y.to_numpy() - constant) ** 2))
            probabilities = probability_metrics(y, p)
            record = {
                "split": split, "score": name, "prevalence": y.mean(),
                "baseline_probability": prevalence, "baseline_brier": brier_reference,
                "baseline_log_loss": log_loss(y, constant, labels=[0, 1]),
                "brier_skill": 1 - probabilities["brier_score"] / brier_reference,
                **probabilities,
            }
            for scheme, edges in (("fixed_probability", FIXED_BINS), ("validation_quantile", quantile_edges)):
                rows = reliability(y, p, edges)
                record[f"ece_{scheme}"] = sum(
                    row["rows"] * abs(row["observed_minus_predicted"])
                    for row in rows if row["rows"]
                ) / len(y)
                bins.extend({"split": split, "score": name, "binning": scheme, **row} for row in rows)
            summary.append(record)
    return pd.DataFrame(summary), pd.DataFrame(bins)


def paired_brier_intervals(
    y: pd.Series, predictions: dict[str, Probabilities], prevalence: float, repeats: int, seed: int
) -> dict[str, list[float]]:
    """Bootstrap Brier comparisons using the same class-stratified rows for all scores."""
    target = y.to_numpy()
    errors = np.column_stack((
        (target - prevalence)**2,
        (target - predictions["raw"])**2,
        (target - predictions["sigmoid"])**2,
    ))
    positives = np.flatnonzero(target == 1)
    negatives = np.flatnonzero(target == 0)
    rng = np.random.default_rng(seed)
    comparisons = []
    for _ in range(repeats):
        sample = np.concatenate([
            rng.choice(group, len(group), replace=True) for group in (negatives, positives)
        ])
        baseline, raw, sigmoid = errors[sample].mean(axis=0)
        comparisons.append((1 - raw / baseline, 1 - sigmoid / baseline, raw - sigmoid))
    keys = ("raw_brier_skill", "sigmoid_brier_skill", "raw_minus_sigmoid_brier")
    intervals = np.quantile(comparisons, [.025, .975], axis=0)
    return {name: bounds.tolist() for name, bounds in zip(keys, intervals.T)}


def alert_metrics(y: pd.Series, p: Probabilities, threshold: float) -> dict:
    """Flatten operating-point metrics for population and subgroup reporting.

    F2 is reported by definition here, independent of the configured threshold beta.
    """
    row = operating_point(y, p, threshold, beta=2)
    (tn, fp), (fn, tp) = row.pop("confusion_matrix")
    row["f2"] = row.pop("f_beta")
    return {
        **row, "alert_rate": row["alerts"] / len(y),
        "true_positives": tp, "false_positives": fp, "false_negatives": fn, "true_negatives": tn,
    }


def subgroup_diagnostics(
    train: pd.DataFrame, X: pd.DataFrame, y: pd.Series, p: Probabilities, threshold: float
) -> tuple[pd.DataFrame, list[float]]:
    """Compare observed business and missingness groups at the same alert threshold."""
    cuts = train["annual_income"].quantile([.25, .5, .75]).tolist()
    income_bins = np.unique(np.r_[-np.inf, cuts, np.inf])
    quartiles = pd.Series(assign_bins(X["annual_income"].to_numpy(), income_bins) + 1, index=X.index)
    groups = {
        "loan_type": X["loan_type"].fillna("missing"),
        "employment_type": X["employment_type"].fillna("missing"),
        "annual_income_training_quartile": quartiles.astype(str).where(X["annual_income"].notna(), "missing"),
        "employment_length_missingness": X["employment_length"].isna().map({True: "missing", False: "observed"}),
        "revolving_balance_missingness": X["revolving_balance"].isna().map({True: "missing", False: "observed"}),
    }
    rows = []
    for grouping, groups_for_row in groups.items():
        for label in sorted(groups_for_row.unique()):
            mask = groups_for_row.eq(label).to_numpy()
            target, scores = y.iloc[mask], p[mask]
            positives = int(target.sum())
            negatives = len(target) - positives
            alerts = scores >= threshold
            tp = int(np.count_nonzero(alerts & (target.to_numpy() == 1)))
            fp = int(alerts.sum()) - tp
            fn = positives - tp
            row = {
                "grouping": grouping, "group": label, "rows": len(target),
                "defaults": positives, "default_rate": target.mean(), "mean_probability": scores.mean(),
                "alerts": int(alerts.sum()), "alert_rate": alerts.mean(), "true_positives": tp,
                "false_positives": fp, "false_negatives": fn,
                "false_positive_rate": fp / negatives if negatives else None,
                "false_negative_rate": fn / positives if positives else None,
                "small_class_count": min(positives, negatives) < MIN_GROUP_CLASS_COUNT,
            }
            row["fpr_ci_low"], row["fpr_ci_high"] = wilson(fp, negatives)
            row["fnr_ci_low"], row["fnr_ci_high"] = wilson(fn, positives)
            if positives and negatives:
                metrics = probability_metrics(target, scores)
                row.update({metric: metrics[metric] for metric in ("roc_auc", "average_precision", "brier_score")})
            rows.append(row)
    return pd.DataFrame(rows), cuts


def distribution_diagnostics(train: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Measure train-to-holdout marginal differences with training-defined bins."""
    rows = []
    for feature in FEATURES:
        a, b = train[feature], test[feature]
        a_median, b_median = None, None
        unseen = None
        if feature in NUMERIC:
            a_median, b_median = a.median(), b.median()
            cuts = a.dropna().quantile(np.arange(1, 10) / 10).to_numpy()
            edges = np.unique(np.r_[-np.inf, cuts, np.inf])
            a_bins = pd.Series(assign_bins(a.to_numpy(), edges)).where(a.notna().to_numpy(), -1)
            b_bins = pd.Series(assign_bins(b.to_numpy(), edges)).where(b.notna().to_numpy(), -1)
        else:
            a_bins, b_bins = a.fillna("__missing__"), b.fillna("__missing__")
            unseen = int((b.notna() & ~b.isin(a.dropna().unique())).sum())
        aligned = pd.concat([a_bins.value_counts(normalize=True), b_bins.value_counts(normalize=True)], axis=1).fillna(0)
        rows.append({
            "feature": feature, "jensen_shannon_distance_base2": float(jensenshannon(aligned.iloc[:, 0], aligned.iloc[:, 1], base=2)),
            "train_missing_rate": a.isna().mean(), "test_missing_rate": b.isna().mean(),
            "train_median": a_median, "test_median": b_median, "test_unseen_category_rows": unseen,
        })
    return pd.DataFrame(rows)


def changed_rows(original: pd.DataFrame, perturbed: pd.DataFrame) -> int:
    """Count rows in which at least one feature differs after a perturbation.

    A cell counts as changed when exactly one side is missing, or both sides are
    observed and unequal. A cell that is missing before and after is unchanged,
    as is a value that a perturbation maps to itself (for example a zero balance
    scaled by 1.2, or a utilization of 1.0 capped at 1.0). The two frames must
    share the same row labels, row order, and columns, because perturbed scores
    are compared with the original scores by position.
    """
    if not perturbed.index.equals(original.index) or not perturbed.columns.equals(original.columns):
        raise ValueError("A perturbed frame must keep the original row order and columns")
    differs = (original.notna() | perturbed.notna()) & ~original.eq(perturbed)
    return int(differs.any(axis=1).sum())


def robustness_diagnostics(
    X: pd.DataFrame, y: pd.Series, p: Probabilities, artifact: ModelArtifact, seed: int
) -> pd.DataFrame:
    """Perturb validation inputs and retain the reference model and labels.

    Each scenario reports how many rows actually changed, ranking and probability
    metrics, alert metrics at the frozen threshold, and score and alert changes
    relative to the unperturbed scores ``p`` (aligned with the rows of ``X``).
    """
    random = np.random.default_rng(seed)
    sample = random.choice(len(X), size=int(STRESS_FRACTION * len(X)), replace=False)
    threshold = artifact.threshold
    estimator = artifact.estimator
    rows = []

    def record(scenario: str, change: pd.DataFrame) -> None:
        affected = changed_rows(X, change)
        scores = estimator.predict_proba(change)[:, 1]
        absolute = np.abs(scores - p)
        point = alert_metrics(y, scores, threshold)
        rows.append({
            "scenario": scenario, "rows_with_changed_inputs": affected,
            **probability_metrics(y, scores), **point,
            "mean_absolute_score_change": absolute.mean(), "p95_absolute_score_change": np.quantile(absolute, .95),
            "max_absolute_score_change": absolute.max(),
            "alert_up_flips": int(np.count_nonzero((p < threshold) & (scores >= threshold))),
            "alert_down_flips": int(np.count_nonzero((p >= threshold) & (scores < threshold))),
            "alert_flip_rate": float(np.mean((p >= threshold) != (scores >= threshold))),
        })

    record("unperturbed_repeat", X)
    for feature in FEATURES:
        changed = X.copy()
        changed.loc[X.index[sample], feature] = np.nan
        record(f"mask_20pct_{feature}", changed)
    for feature in CATEGORICAL:
        changed = X.copy()
        changed.loc[X.index[sample], feature] = "unseen validation category"
        record(f"unseen_20pct_{feature}", changed)
    record("annual_income_minus_10pct", X.assign(annual_income=X["annual_income"] * .90))
    record("revolving_balance_plus_20pct", X.assign(revolving_balance=X["revolving_balance"] * 1.20))
    record("credit_utilization_plus_10pp", X.assign(credit_utilization=(X["credit_utilization"] + .10).clip(upper=1)))
    return pd.DataFrame(rows)


def reference_predictions(
    splits: dict[str, tuple[pd.DataFrame, pd.Series]], artifact: ModelArtifact, reference: dict
) -> dict[str, dict[str, Probabilities]]:
    """Recover both frozen score variants and require agreement with the original report."""
    fitted = artifact.estimator
    if (artifact.calibration != "sigmoid" or not isinstance(fitted, CalibratedClassifierCV)
            or fitted.method != "sigmoid" or fitted.ensemble is not False
            or len(fitted.calibrated_classifiers_) != 1):
        raise ValueError("Expected the reference sigmoid bundle with one fitted base pipeline")
    raw = fitted.calibrated_classifiers_[0].estimator
    for key, value in reference["model_params"].items():
        if raw.get_params()[key] != value:
            raise ValueError(f"Bundle parameter {key} does not match the reference")
    predictions = {}
    for split_name in ("validation", "test"):
        X, y = splits[split_name]
        predictions[split_name] = {}
        for method, estimator in (("raw", raw), ("sigmoid", fitted)):
            scores = estimator.predict_proba(X)[:, 1]
            matching = reference[split_name]["probability_metrics"][method]
            for metric, value in probability_metrics(y, scores).items():
                if not np.isclose(value, matching[metric], rtol=0, atol=1e-10):
                    raise ValueError(f"{split_name} {method} {metric} does not reproduce the reference")
            predictions[split_name][method] = scores
        recorded = reference[split_name]["at_selected_threshold"]["confusion_matrix"]
        actual = operating_point(y, predictions[split_name]["sigmoid"], artifact.threshold, beta=2)
        if actual["confusion_matrix"] != recorded:
            raise ValueError(f"{split_name} confusion matrix does not reproduce the reference")
    return predictions


def validate(data_dir: Path, model: Path, reference_path: Path, output: Path) -> None:
    """Run diagnostics with the recorded configuration and write aggregate evidence."""
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new directory.")
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    config = ExperimentConfig(**reference["config"])
    fingerprints = source_fingerprints(data_dir)
    if fingerprints != reference["source_sha256"] or list(FEATURES) != reference["features"]:
        raise ValueError("Training source fingerprints or features differ from the reference")
    artifact = load_artifact(model)
    if (artifact.model_name != reference["model"] or artifact.calibration != reference["calibration"]
            or artifact.threshold != reference["validation"]["at_selected_threshold"]["threshold"]):
        raise ValueError("Model identity, calibration, or threshold differs from the reference")

    logger.info("Reconstructing the original split")
    splits = split_dataset(*load_dataset(data_dir), config)
    if source_fingerprints(data_dir) != fingerprints:
        raise ValueError("Training sources changed while loading")
    for name, (_, y) in splits.items():
        counts = reference["splits"][name]
        if len(y) != counts["rows"] or y.sum() != counts["defaults"]:
            raise ValueError(f"{name} partition does not match the reference")
    train, y_train = splits["train"]
    val, y_val = splits["validation"]
    test, y_test = splits["test"]
    outcomes = {"validation": y_val, "test": y_test}
    threshold = artifact.threshold

    with threadpool_limits(limits=1):
        predictions = reference_predictions(splits, artifact, reference)
        calibration, bins = calibration_diagnostics(outcomes, predictions, float(y_train.mean()))
        brier_intervals = paired_brier_intervals(
            y_test, predictions["test"], float(y_train.mean()), config.bootstrap_repeats, config.seed
        )
        points = pd.DataFrame([
            {"split": name, "reference_operating_point": t == threshold, **alert_metrics(y, predictions[name]["sigmoid"], t)}
            for name, y in outcomes.items() for t in sorted({*THRESHOLDS, threshold})
        ])
        subgroups, income_cuts = subgroup_diagnostics(train, test, y_test, predictions["test"]["sigmoid"], threshold)
        distributions = distribution_diagnostics(train, test)
        logger.info("Scoring fixed perturbations on validation")
        stress = robustness_diagnostics(val, y_val, predictions["validation"]["sigmoid"], artifact, config.seed)
        order = np.random.default_rng(config.seed).permutation(len(val))
        reverse_scores = artifact.estimator.predict_proba(val.iloc[order])[:, 1][np.argsort(order)]
        reorder_delta = np.abs(reverse_scores - predictions["validation"]["sigmoid"])

    with model.open("rb") as file:
        model_hash = file_digest(file, "sha256").hexdigest()
    metadata = {
        "config": asdict(config),
        "source_sha256": fingerprints,
        "model_sha256": model_hash,
        "reference_metrics_sha256": sha256(reference_path.read_bytes()).hexdigest(),
        "splits": reference["splits"],
        "ordered_test_customer_keys_sha256": sha256(test.index.to_numpy(dtype="<i8").tobytes()).hexdigest(),
        "model": artifact.model_name, "calibration": artifact.calibration, "threshold": threshold,
        "constant_probability": float(y_train.mean()), "income_quartile_boundaries": income_cuts,
        "fixed_probability_bin_edges": FIXED_BINS.tolist(),
        "threshold_grid": sorted({*THRESHOLDS, threshold}),
        "minimum_rows_per_reliability_bin_flag": MIN_BIN_ROWS,
        "minimum_class_count_per_subgroup_flag": MIN_GROUP_CLASS_COUNT,
        "nominal_fixed_score_reproduced": True,
        "test_brier_bootstrap_95_ci": brier_intervals,
        "reordered_validation_scores_max_absolute_difference": float(reorder_delta.max()),
        "reordered_validation_alert_disagreements": int(np.count_nonzero(
            (reverse_scores >= threshold) != (predictions["validation"]["sigmoid"] >= threshold)
        )),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".validation-") as staging:
        staged = Path(staging) / "results"
        staged.mkdir()
        (staged / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        for name, frame in {
            "calibration_summary": calibration, "calibration_bins": bins, "thresholds": points,
            "subgroups": subgroups, "distributions": distributions, "robustness": stress,
        }.items():
            frame.to_csv(staged / f"{name}.csv", index=False)
        plot_calibration(staged, bins)
        plot_thresholds(staged, points)
        staged.rename(output)


def main() -> None:
    """Validate the local reference model and save aggregate diagnostics."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model", type=Path, default=Path("artifacts/reference/model.joblib"))
    parser.add_argument("--reference-metrics", type=Path, default=Path("reports/reference/metrics.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/validation"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        validate(args.data_dir, args.model, args.reference_metrics, args.output_dir)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"Validation failed: {error}\n")
    print(f"Saved diagnostics to {args.output_dir}")


if __name__ == "__main__":
    main()
