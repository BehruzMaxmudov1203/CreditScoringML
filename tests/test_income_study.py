"""Check income-group boundaries, subgroup metrics, and the ablation schema."""

import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from credit_scoring.income_study import difference_interval, group_metrics, income_free_pipeline, income_groups
from credit_scoring.models import make_pipeline


class IncomeStudyTests(unittest.TestCase):
    def test_training_cutoffs_use_upper_quartile_for_an_exact_boundary(self) -> None:
        data = pd.DataFrame({"annual_income": [28000, 28200, 41100, 59199, 59200]})
        np.testing.assert_array_equal(income_groups(data, [28200, 41100, 59200]), [1, 2, 3, 3, 4])

    def test_confusion_metrics_use_correct_denominators(self) -> None:
        y = pd.Series([0, 0, 0, 1, 1])
        p = np.array([.01, .2, .3, .3, .4])
        row = group_metrics(y, p, .3)
        self.assertEqual([row[k] for k in ("tp", "fp", "tn", "fn")], [2, 1, 2, 0])
        self.assertAlmostEqual(row["specificity"], 2 / 3)
        self.assertAlmostEqual(row["precision"], 2 / 3)
        self.assertEqual(row["recall"], 1)
        self.assertLess(row["recall_ci_low"], 1)
        self.assertIsNone(group_metrics(y, p, 1)["precision"])

    def test_slices_without_defaults_or_alerts_report_undefined_metrics(self) -> None:
        # Regression: F2 used to raise ZeroDivisionError with no defaults and no alerts.
        row = group_metrics(pd.Series([0, 0, 0]), np.array([.1, .2, .3]), .5)
        self.assertEqual([row[k] for k in ("tp", "fp", "tn", "fn")], [0, 0, 3, 0])
        for key in ("f2", "precision", "recall", "fnr", "roc_auc", "average_precision"):
            self.assertIsNone(row[key], key)
        self.assertEqual(row["fpr"], 0)
        self.assertAlmostEqual(row["brier_score"], (.01 + .04 + .09) / 3)
        only_defaults = group_metrics(pd.Series([1, 1]), np.array([.2, .7]), .5)
        self.assertEqual(only_defaults["f2"], 5 / 9)
        self.assertIsNone(only_defaults["fpr"])
        self.assertIsNone(only_defaults["roc_auc"])

    def test_extreme_difference_has_finite_nonzero_interval_width(self) -> None:
        gap, low, high = difference_interval((54, 54), (49, 525))
        self.assertAlmostEqual(gap, 1 - 49 / 525)
        self.assertTrue(0 < low < gap < high < 1)

    def test_ablation_preserves_reference_and_excludes_only_income(self) -> None:
        raw = make_pipeline(HistGradientBoostingClassifier(max_leaf_nodes=7))
        ablated = income_free_pipeline(raw)
        raw_columns = [c for _, _, cols in raw["preprocess"].transformers for c in cols]
        ablated_columns = [c for _, _, cols in ablated["preprocess"].transformers for c in cols]
        self.assertEqual(ablated_columns, [c for c in raw_columns if c != "annual_income"])
        self.assertIn("annual_income", raw_columns)
        self.assertEqual(ablated["model"].get_params(), raw["model"].get_params())


if __name__ == "__main__":
    unittest.main()
