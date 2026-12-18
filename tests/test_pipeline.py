"""End-to-end checks of the training protocol on small synthetic source tables.

These tests run the real ``train`` function with the fastest valid settings. They
check that a run writes complete evidence, that it is bit-for-bit repeatable, and
that the test partition cannot influence anything fitted or selected.
"""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np
import pandas as pd

from credit_scoring import data, train
from credit_scoring.artifacts import load_artifact
from credit_scoring.predict import read_applications
from fixtures import EXAMPLES, FAST_CONFIG, synthetic_labels, typed_features, write_sources

EVIDENCE = (
    "metrics.json", "cv_results.csv", "permutation_importance.csv", "logistic_coefficients.csv",
    "evaluation.png", "permutation_importance.png", "model.joblib",
)


def scramble_test_partition(X: pd.DataFrame, y: pd.Series, config) -> dict:
    """Split normally, then replace the test rows' features and labels with permuted values."""
    splits = data.split_dataset(X, y, config)
    X_test, y_test = splits["test"]
    rng = np.random.default_rng(99)
    scrambled = X_test.apply(lambda column: column.to_numpy()[rng.permutation(len(column))])
    splits["test"] = (scrambled, pd.Series(rng.permutation(y_test.to_numpy()), index=y_test.index))
    return splits


def digest(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


class TrainingProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.temp = TemporaryDirectory()
        root = Path(cls.temp.name)
        cls.data_dir = root / "data"
        cls.data_dir.mkdir()
        X = typed_features(600, seed=5)
        write_sources(cls.data_dir, X, synthetic_labels(X, seed=5))
        cls.first, cls.second, cls.scrambled = (root / name for name in ("first", "second", "scrambled"))
        cls.metrics = train.train(cls.data_dir, cls.first, FAST_CONFIG)
        train.train(cls.data_dir, cls.second, FAST_CONFIG)
        with mock.patch.object(train, "split_dataset", side_effect=scramble_test_partition):
            train.train(cls.data_dir, cls.scrambled, FAST_CONFIG)

    @classmethod
    def tearDownClass(cls) -> None:
        cls.temp.cleanup()

    def read_metrics(self, run: Path) -> dict:
        return json.loads((run / "metrics.json").read_text(encoding="utf-8"))

    def test_run_writes_complete_consistent_evidence(self) -> None:
        self.assertEqual(sorted(path.name for path in self.first.iterdir()), sorted(EVIDENCE))
        metrics = self.metrics
        self.assertEqual(metrics["splits"]["train"]["rows"] + metrics["splits"]["validation"]["rows"]
                         + metrics["splits"]["test"]["rows"], 600)
        self.assertIn(metrics["calibration"], ("raw", "sigmoid"))
        artifact = load_artifact(self.first / "model.joblib")
        self.assertEqual(artifact.threshold, metrics["validation"]["at_selected_threshold"]["threshold"])
        self.assertEqual(artifact.model_name, metrics["model"])
        for split in ("validation", "test"):
            for name, values in metrics[split]["probability_metrics"].items():
                with self.subTest(split=split, score=name):
                    self.assertTrue(0 <= values["roc_auc"] <= 1 and 0 < values["mean_probability"] < 1)
        low, high = metrics["test"]["bootstrap_95_ci"]["average_precision"]
        self.assertLess(low, high)
        cv = pd.read_csv(self.first / "cv_results.csv")
        self.assertEqual(cv.iloc[0]["model"], metrics["model"])
        self.assertTrue(cv["mean_test_ap"].is_monotonic_decreasing)
        predictions = artifact.predict(read_applications(EXAMPLES))
        self.assertTrue(predictions["default_probability"].between(0, 1).all())

    def test_repeated_run_is_bit_for_bit_identical(self) -> None:
        for name in EVIDENCE:
            if name.endswith(".png"):
                continue
            with self.subTest(file=name):
                self.assertEqual(digest(self.first / name), digest(self.second / name))

    def test_test_partition_cannot_influence_fitting_or_decisions(self) -> None:
        normal, scrambled = self.read_metrics(self.first), self.read_metrics(self.scrambled)
        for name in ("model.joblib", "cv_results.csv", "permutation_importance.csv", "logistic_coefficients.csv"):
            with self.subTest(file=name):
                self.assertEqual(digest(self.first / name), digest(self.scrambled / name))
        for key in ("model", "model_params", "calibration", "validation", "splits"):
            with self.subTest(key=key):
                self.assertEqual(normal[key], scrambled[key])
        # The scrambling did reach the test evaluation.
        self.assertNotEqual(normal["test"]["probability_metrics"], scrambled["test"]["probability_metrics"])

    def test_refuses_to_overwrite_a_completed_run(self) -> None:
        before = digest(self.first / "model.joblib")
        with self.assertRaises(FileExistsError):
            train.train(self.data_dir, self.first, FAST_CONFIG)
        self.assertEqual(digest(self.first / "model.joblib"), before)


if __name__ == "__main__":
    unittest.main()
