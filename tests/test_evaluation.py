"""Metric definitions, threshold selection, and bootstrap behavior."""

import unittest

import numpy as np
import pandas as pd
from sklearn.metrics import fbeta_score

from credit_scoring.evaluation import (
    bootstrap_intervals, check_probabilities, choose_threshold, operating_point, probability_metrics,
)


class MetricTests(unittest.TestCase):
    def test_uninformative_scores_have_chance_auc_and_prevalence_ap(self) -> None:
        y = pd.Series([1] * 51 + [0] * 949)
        metrics = probability_metrics(y, np.full(len(y), 0.3))
        self.assertAlmostEqual(metrics["roc_auc"], 0.5)
        self.assertAlmostEqual(metrics["average_precision"], 0.051)
        self.assertAlmostEqual(metrics["mean_probability"], 0.3)

    def test_rejects_invalid_probabilities_and_labels(self) -> None:
        y = pd.Series([0, 1, 0])
        for p in (np.array([0.1, np.nan, 0.2]), np.array([0.1, 1.2, 0.2]), np.array([-0.1, 0.5, 0.2]),
                  np.array([0.1, 0.2]), np.array([[0.1, 0.2, 0.3]])):
            with self.subTest(p=p):
                with self.assertRaises(ValueError):
                    check_probabilities(y, p)
        with self.assertRaisesRegex(ValueError, "coded 0"):
            probability_metrics(pd.Series([0, 2, 0]), np.array([0.1, 0.2, 0.3]))

    def test_operating_point_counts_and_inclusive_threshold(self) -> None:
        y = pd.Series([0, 0, 1, 1, 0])
        point = operating_point(y, np.array([0.1, 0.5, 0.5, 0.2, 0.7]), 0.5, beta=2)
        self.assertEqual(point["confusion_matrix"], [[1, 2], [1, 1]])
        self.assertEqual(point["alerts"], 3)
        self.assertAlmostEqual(point["precision"], 1 / 3)
        self.assertAlmostEqual(point["false_positive_rate"], 2 / 3)
        self.assertAlmostEqual(point["false_negative_rate"], 0.5)

    def test_operating_point_reports_undefined_rates_as_none(self) -> None:
        # Regression: a slice with a single class used to raise ZeroDivisionError.
        negatives = operating_point(pd.Series([0, 0]), np.array([0.1, 0.9]), 0.5, beta=2)
        self.assertIsNone(negatives["false_negative_rate"])
        self.assertEqual(negatives["false_positive_rate"], 0.5)
        positives = operating_point(pd.Series([1, 1]), np.array([0.1, 0.9]), 0.5, beta=2)
        self.assertIsNone(positives["false_positive_rate"])
        self.assertEqual(positives["false_negative_rate"], 0.5)


class ThresholdTests(unittest.TestCase):
    def test_threshold_maximizes_f_beta(self) -> None:
        y = pd.Series([0, 0, 1, 0, 1])
        probabilities = np.array([0.05, 0.1, 0.2, 0.3, 0.8])
        threshold = choose_threshold(y, probabilities, beta=2)
        score = fbeta_score(y, probabilities >= threshold, beta=2)
        self.assertEqual(threshold, 0.2)
        self.assertEqual(score, max(fbeta_score(y, probabilities >= p, beta=2) for p in probabilities))

    def test_exact_ties_choose_the_highest_threshold(self) -> None:
        y = pd.Series([0, 0, 1, 0, 0, 1])
        probabilities = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        f1 = {t: fbeta_score(y, probabilities >= t, beta=1) for t in (0.3, 0.6)}
        self.assertAlmostEqual(f1[0.3], f1[0.6])
        self.assertEqual(choose_threshold(y, probabilities, beta=1), 0.6)

    def test_threshold_needs_positive_labels(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least one default"):
            choose_threshold(pd.Series([0, 0, 0]), np.array([0.1, 0.2, 0.3]), beta=2)


class BootstrapTests(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        self.y = pd.Series(rng.uniform(size=400) < 0.2).astype(int)
        self.p = np.clip(0.2 + 0.3 * (self.y - 0.2) + rng.normal(0, 0.15, 400), 0, 1)

    def test_intervals_are_seeded_ordered_and_contain_the_estimate(self) -> None:
        first = bootstrap_intervals(self.y, self.p, repeats=200, seed=1)
        self.assertEqual(first, bootstrap_intervals(self.y, self.p, repeats=200, seed=1))
        self.assertNotEqual(first, bootstrap_intervals(self.y, self.p, repeats=200, seed=2))
        estimate = probability_metrics(self.y, self.p)
        for name, (low, high) in first.items():
            self.assertLess(low, high)
            self.assertTrue(low <= estimate[name] <= high, name)

    def test_bootstrap_needs_both_classes(self) -> None:
        with self.assertRaisesRegex(ValueError, "both classes"):
            bootstrap_intervals(pd.Series([0, 0, 0]), np.array([0.1, 0.2, 0.3]), repeats=100, seed=0)


if __name__ == "__main__":
    unittest.main()
