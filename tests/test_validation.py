"""Regression checks for held-out diagnostics and uncertainty calculations."""

import unittest

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression

from credit_scoring.artifacts import ModelArtifact
from credit_scoring.data import FEATURES
from credit_scoring.models import make_pipeline
from credit_scoring.validate import (
    STRESS_FRACTION, alert_metrics, assign_bins, calibration_diagnostics, changed_rows,
    distribution_diagnostics, paired_brier_intervals, reliability, robustness_diagnostics,
    subgroup_diagnostics, wilson,
)
from fixtures import synthetic_labels, typed_features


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
        self.assertTrue(all(row["sparse_rows"] for row in table))

    def test_bins_are_left_closed_and_include_the_last_edge(self) -> None:
        edges = np.array([0, .1, .2, 1])
        np.testing.assert_array_equal(assign_bins(np.array([0, .0999, .1, .2, 1]), edges), [0, 0, 1, 2, 2])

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
            # Every score falls in the fixed [0.20, 0.30) bin: |0.75 - 0.20| = 0.55.
            self.assertAlmostEqual(row.ece_fixed_probability, .55)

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

    def test_paired_brier_intervals_are_seeded_and_ordered(self) -> None:
        y = pd.Series([0] * 80 + [1] * 20)
        rng = np.random.default_rng(0)
        predictions = {"raw": rng.uniform(size=100), "sigmoid": np.clip(0.2 + 0.4 * (y - 0.2) + rng.normal(0, .1, 100), 0, 1)}
        first = paired_brier_intervals(y, predictions, 0.2, repeats=200, seed=3)
        self.assertEqual(first, paired_brier_intervals(y, predictions, 0.2, repeats=200, seed=3))
        for low, high in first.values():
            self.assertLessEqual(low, high)
        self.assertGreater(first["raw_minus_sigmoid_brier"][0], 0)


class ChangedRowTests(unittest.TestCase):
    """Pin the definition used for ``rows_with_changed_inputs`` in robustness.csv."""

    def setUp(self) -> None:
        self.original = pd.DataFrame({
            "balance": [0.0, 10.0, np.nan, 5.0],
            "utilization": [1.0, 0.5, 0.95, np.nan],
            "category": ["a", np.nan, "b", "c"],
        }, index=[7, 3, 9, 1]).astype({"category": object})

    def test_counts_only_rows_whose_values_actually_change(self) -> None:
        o = self.original
        self.assertEqual(changed_rows(o, o.copy()), 0)
        # Zero stays zero and missing stays missing under scaling.
        self.assertEqual(changed_rows(o, o.assign(balance=o["balance"] * 1.2)), 2)
        # A value already at the cap is unchanged; missing stays missing.
        self.assertEqual(changed_rows(o, o.assign(utilization=(o["utilization"] + .1).clip(upper=1))), 2)
        # Masking an already-missing cell is not a change.
        masked = o.copy()
        masked.loc[[9, 1], "balance"] = np.nan
        self.assertEqual(changed_rows(o, masked), 1)
        # Filling a missing cell or introducing a new category is a change.
        novel = o.copy()
        novel.loc[[7, 3], "category"] = "unseen"
        self.assertEqual(changed_rows(o, novel), 2)

    def test_counts_a_row_once_when_several_columns_change(self) -> None:
        o = self.original
        self.assertEqual(changed_rows(o, o.assign(balance=o["balance"] + 1, category="z")), 4)

    def test_rejects_reordered_or_reshaped_frames(self) -> None:
        o = self.original
        for perturbed in (o.iloc[::-1], o.drop(columns="category"), o.reset_index(drop=True)):
            with self.subTest(index=list(perturbed.index), columns=list(perturbed.columns)):
                with self.assertRaisesRegex(ValueError, "row order and columns"):
                    changed_rows(o, perturbed)


class DiagnosticsOnFittedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.X = typed_features(500, seed=4)
        cls.y = synthetic_labels(cls.X, seed=4)
        model = CalibratedClassifierCV(
            make_pipeline(LogisticRegression()), method="sigmoid", cv=3, ensemble=False
        ).fit(cls.X, cls.y)
        cls.p = model.predict_proba(cls.X)[:, 1]
        cls.artifact = ModelArtifact(model, "logistic_regression", "sigmoid", float(np.quantile(cls.p, .7)))
        cls.table = robustness_diagnostics(cls.X, cls.y, cls.p, cls.artifact, seed=11).set_index("scenario")

    def test_unperturbed_repeat_is_identical(self) -> None:
        row = self.table.loc["unperturbed_repeat"]
        self.assertEqual(row["rows_with_changed_inputs"], 0)
        self.assertEqual(row["max_absolute_score_change"], 0)
        self.assertEqual(row["alert_flip_rate"], 0)

    def test_changed_row_counts_match_the_inputs(self) -> None:
        X, table = self.X, self.table
        sample = np.random.default_rng(11).choice(len(X), size=int(STRESS_FRACTION * len(X)), replace=False)
        for feature in FEATURES:
            already_missing = int(X[feature].iloc[sample].isna().sum())
            self.assertEqual(table.loc[f"mask_20pct_{feature}", "rows_with_changed_inputs"],
                             len(sample) - already_missing, feature)
        self.assertEqual(table.loc["annual_income_minus_10pct", "rows_with_changed_inputs"], len(X))
        self.assertEqual(table.loc["revolving_balance_plus_20pct", "rows_with_changed_inputs"],
                         int(X["revolving_balance"].gt(0).sum()))
        self.assertEqual(table.loc["credit_utilization_plus_10pp", "rows_with_changed_inputs"],
                         int(X["credit_utilization"].lt(1).sum()))

    def test_alert_flips_add_up(self) -> None:
        for scenario, row in self.table.iterrows():
            with self.subTest(scenario=scenario):
                self.assertAlmostEqual(row["alert_flip_rate"] * len(self.X), row["alert_up_flips"] + row["alert_down_flips"])
                baseline_alerts = int((self.p >= self.artifact.threshold).sum())
                self.assertEqual(row["alerts"], baseline_alerts + row["alert_up_flips"] - row["alert_down_flips"])

    def test_distribution_distance_is_zero_for_identical_samples_and_counts_unseen_levels(self) -> None:
        same = distribution_diagnostics(self.X, self.X)
        np.testing.assert_allclose(same["jensen_shannon_distance_base2"], 0, atol=1e-7)
        shifted = self.X.assign(loan_type=["boat"] * 5 + list(self.X["loan_type"].iloc[5:]))
        table = distribution_diagnostics(self.X, shifted).set_index("feature")
        self.assertEqual(table.loc["loan_type", "test_unseen_category_rows"], 5)
        self.assertGreater(table.loc["loan_type", "jensen_shannon_distance_base2"], 0)

    def test_subgroups_use_training_income_cutoffs(self) -> None:
        train = self.X.iloc[:300]
        table, cuts = subgroup_diagnostics(train, self.X.iloc[300:], self.y.iloc[300:], self.p[300:], self.artifact.threshold)
        self.assertEqual(cuts, train["annual_income"].quantile([.25, .5, .75]).tolist())
        income = table[table["grouping"] == "annual_income_training_quartile"]
        self.assertEqual(income["rows"].sum(), 200)
        expected = np.bincount(assign_bins(self.X["annual_income"].iloc[300:].to_numpy(), np.r_[-np.inf, cuts, np.inf]))
        np.testing.assert_array_equal(income.sort_values("group")["rows"], expected)
        missing = table[table["grouping"] == "employment_length_missingness"].set_index("group")
        self.assertEqual(missing.loc["missing", "rows"], int(self.X["employment_length"].iloc[300:].isna().sum()))


if __name__ == "__main__":
    unittest.main()
