"""Train and evaluate the credit scoring benchmark, then persist one complete run.

Protocol: model families and hyperparameters are compared by cross-validated
average precision on the training split only. The validation split then chooses
between raw and sigmoid-calibrated probabilities (Brier score) and sets the alert
threshold (maximum F-beta). Both decisions are frozen before the test split is
scored once.
"""

import argparse
from dataclasses import asdict
from importlib.metadata import version
import json
import logging
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits

from .artifacts import ModelArtifact
from .config import ExperimentConfig
from .data import FEATURES, load_dataset, source_fingerprints, split_dataset
from .evaluation import bootstrap_intervals, choose_threshold, operating_point, probability_metrics
from .models import compare_models
from .plots import plot_evaluation, plot_importance

logger = logging.getLogger(__name__)


def train(data_dir: Path, output_dir: Path, config: ExperimentConfig) -> dict:
    """Select on training folds, set the decision on validation, and score one holdout."""
    if output_dir.exists():
        raise FileExistsError(f"Output already exists: {output_dir}. Choose a new output directory.")
    logger.info("Loading the four source tables and validating customer joins")
    fingerprints = source_fingerprints(data_dir)
    X, y = load_dataset(data_dir)
    if fingerprints != source_fingerprints(data_dir):
        raise ValueError("Source files changed while loading; retry with stable inputs")
    splits = split_dataset(X, y, config)
    X_train, y_train = splits["train"]
    X_val, y_val = splits["validation"]
    cv = StratifiedKFold(n_splits=config.cv_folds, shuffle=True, random_state=config.seed)

    with threadpool_limits(limits=1):
        searches, comparison = compare_models(X_train, y_train, cv, config.seed)
        best_name = str(comparison.iloc[0]["model"])
        raw = searches[best_name].best_estimator_
        logger.info("Selected %s; fitting sigmoid calibration on out-of-fold training scores", best_name)
        sigmoid = CalibratedClassifierCV(clone(raw), method="sigmoid", cv=cv, ensemble=False)
        sigmoid.fit(X_train, y_train)
        estimators = {"raw": raw, "sigmoid": sigmoid}

        val_probabilities = {name: model.predict_proba(X_val)[:, 1] for name, model in estimators.items()}
        val_probability_metrics = {name: probability_metrics(y_val, p) for name, p in val_probabilities.items()}
        calibration = min(estimators, key=lambda name: val_probability_metrics[name]["brier_score"])
        chosen = estimators[calibration]
        val_p = val_probabilities[calibration]
        threshold = choose_threshold(y_val, val_p, config.threshold_beta)
        artifact = ModelArtifact(chosen, best_name, calibration, threshold)
        logger.info("Validation selected %s probabilities and threshold %.6f", calibration, threshold)

        explanation = permutation_importance(
            chosen, X_val, y_val, scoring="average_precision", n_repeats=config.permutation_repeats,
            random_state=config.seed, n_jobs=1,
        )
        importance = pd.DataFrame({
            "feature": FEATURES,
            "mean_ap_decrease": explanation.importances_mean,
            "std_ap_decrease": explanation.importances_std,
        }).sort_values("mean_ap_decrease", ascending=False)

        logistic = searches["logistic_regression"].best_estimator_
        coefficients = pd.DataFrame({
            "transformed_feature": logistic["preprocess"].get_feature_names_out(),
            "coefficient": logistic["model"].coef_[0],
        })
        coefficients["abs_coefficient"] = coefficients["coefficient"].abs()
        coefficients = coefficients.sort_values("abs_coefficient", ascending=False)

        logger.info("Evaluating the fixed model and threshold on the test partition")
        X_test, y_test = splits["test"]
        test_probabilities = {name: model.predict_proba(X_test)[:, 1] for name, model in estimators.items()}

    beta = config.threshold_beta
    test_p = test_probabilities[calibration]
    metrics = {
        "config": asdict(config),
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            **{name: version(name) for name in (
                "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "openpyxl", "joblib",
            )},
        },
        "source_sha256": fingerprints,
        "features": list(FEATURES),
        "splits": {
            name: {"rows": len(target), "defaults": int(target.sum()), "prevalence": float(target.mean())}
            for name, (_, target) in splits.items()
        },
        "model": best_name,
        "model_params": searches[best_name].best_params_,
        "calibration": calibration,
        "validation": {
            "probability_metrics": val_probability_metrics,
            "at_selected_threshold": operating_point(y_val, val_p, threshold, beta),
            "at_0_5": operating_point(y_val, val_p, 0.5, beta),
        },
        "test": {
            "probability_metrics": {name: probability_metrics(y_test, p) for name, p in test_probabilities.items()},
            "bootstrap_95_ci": bootstrap_intervals(y_test, test_p, config.bootstrap_repeats, config.seed),
            "at_selected_threshold": operating_point(y_test, test_p, threshold, beta),
            "at_0_5": operating_point(y_test, test_p, 0.5, beta),
        },
    }
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    # Stage the run beside its destination so publication is a same-filesystem rename.
    with TemporaryDirectory(dir=output_dir.parent, prefix=".credit-run-") as stage:
        staged = Path(stage) / "results"
        staged.mkdir()
        (staged / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
        comparison.assign(params=comparison["params"].map(json.dumps)).to_csv(staged / "cv_results.csv", index=False)
        importance.to_csv(staged / "permutation_importance.csv", index=False)
        coefficients.to_csv(staged / "logistic_coefficients.csv", index=False)
        plot_evaluation(staged, y_test, test_probabilities, calibration, threshold, beta)
        plot_importance(staged, importance)
        joblib.dump(artifact, staged / "model.joblib", compress=3)
        # A second completed run has a nonempty directory, so rename cannot clobber it.
        staged.rename(output_dir)
    return metrics


def main() -> None:
    """Parse experiment paths and report the persisted holdout scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiment.toml"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/reference"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    try:
        metrics = train(args.data_dir, args.output_dir, ExperimentConfig.from_toml(args.config))
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"Training failed: {error}\n")
    selected = metrics["test"]["probability_metrics"][metrics["calibration"]]
    print(f"Test ROC-AUC {selected['roc_auc']:.4f} | AP {selected['average_precision']:.4f}")
    print(f"Saved model and evidence to {args.output_dir}")


if __name__ == "__main__":
    main()
