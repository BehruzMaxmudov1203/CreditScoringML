"""Regression checks for held-out diagnostics and uncertainty calculations."""

import unittest

import numpy as np
import pandas as pd

from credit_scoring.validate import alert_metrics, calibration_diagnostics, reliability, wilson


class ValidationTests(unittest.TestCase):
    def test_reliability_keeps_edges_and_empty_bins(self) -> None:
        table = reliability(
            pd.Series([0, 1, 1]),
            np.array([0.0, 0.5, 1.0]),
            np.array([0.0, .25, .5, 1.0]),
        )
        self.assertEqual([row["rows"] for row in table], [1, 0, 2])
        self.assertIsNone(table[1]["observed_default_rate"])
        self.assertEqual(table[-1]["defaults"], 2)
        self.assertAlmostEqual(table[-1]["observed_minus_predicted"], .25)

    def test_brier_skill_uses_independent_training_prevalence(self) -> None:
        outcome = pd.Series([0, 1, 1, 1])
        constant = np.full(4, .2)
        summary, _ = calibration_diagnostics(
            {"validation": outcome, "test": outcome},
            {"validation": {"sigmoid": constant}, "test": {"sigmoid": constant}},
            prevalence=.2,
        )
        for row in summary.itertuples():
            self.assertAlmostEqual(row.baseline_brier, .49)
            self.assertAlmostEqual(row.brier_skill, 0)
            self.assertAlmostEqual(row.prevalence, .75)

    def test_threshold_is_inclusive_and_zero_alerts_are_reported(self) -> None:
        target = pd.Series([0, 0, 1, 1])
        scores = np.array([.02, .2, .2, .05])
        row = alert_metrics(target, scores, .2)
        self.assertEqual([row[k] for k in ("alerts", "true_positives", "false_positives", "false_negatives")],
                         [2, 1, 1, 1])
        self.assertEqual(row["f2"], .5)
        self.assertEqual(alert_metrics(target, scores, .5)["precision"], 0)

    def test_wilson_handles_zero_denominators_and_no_events(self) -> None:
        self.assertEqual(wilson(0, 0), (None, None))
        low, high = wilson(0, 100)
        self.assertAlmostEqual(low, 0)
        self.assertAlmostEqual(high, .0369935, places=6)
