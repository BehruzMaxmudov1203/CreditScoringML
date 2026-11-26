"""Regression coverage for data boundaries and preprocessing."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from credit_scoring.config import ExperimentConfig
from credit_scoring.data import DEMOGRAPHICS, FEATURES, FINANCIALS, LABELS, LOANS
from credit_scoring.data import load_dataset, split_dataset, validate_features
from credit_scoring.models import make_pipeline


def applications() -> pd.DataFrame:
    """Small fixture with a missing numeric, a category alias, and currency."""
    return pd.DataFrame([
        ["$40,000", 3, 200, 0.32, 1700, 5000, "FULL_TIME", "Personal Loan"],
        [50_000, None, 300, 0.26, 2000, 6000, "Full-time", "personal"],
        [65_000, 5, 320, 0.72, 2400, 7000, "PT", "Credit Card"],
        [80_000, 7, 340, 0.81, 3100, 8000, "Self Emp", "CC"],
    ], columns=list(FEATURES))


class FeatureValidationTests(unittest.TestCase):
    def test_normalizes_values_and_preserves_missingness(self) -> None:
        clean = validate_features(applications().iloc[:, ::-1])
        self.assertEqual(tuple(clean), FEATURES)
        self.assertEqual(clean.loc[0, "annual_income"], 40_000)
        self.assertEqual(clean.loc[0, "employment_type"], clean.loc[1, "employment_type"])
        self.assertEqual(clean.loc[0, "loan_type"], "personal")
        self.assertEqual(clean.loc[3, "employment_type"], "self employed")
        self.assertTrue(np.isnan(clean.loc[1, "employment_length"]))

    def test_rejects_missing_or_duplicate_columns(self) -> None:
        inputs = applications()
        with self.assertRaisesRegex(ValueError, "Feature schema mismatch"):
            validate_features(inputs.drop(columns="annual_income"))
        with self.assertRaisesRegex(ValueError, "Duplicate feature names"):
            validate_features(pd.concat([inputs, inputs[["annual_income"]]], axis=1))

    def test_rejects_malformed_out_of_range_and_empty_inputs(self) -> None:
        for column, value in (
            ("annual_income", "1,2"), ("loan_amount", 0), ("credit_utilization", 1.01),
            ("revolving_balance", float("inf")), ("employment_length", True), ("loan_type", 17),
        ):
            with self.subTest(column=column, value=value):
                inputs = applications()
                inputs[column] = inputs[column].astype(object)
                inputs.loc[0, column] = value
                with self.assertRaisesRegex(ValueError, column):
                    validate_features(inputs)
        with self.assertRaisesRegex(ValueError, "at least one observed"):
            validate_features(pd.DataFrame([{name: None for name in FEATURES}]))

    def test_fitted_statistics_come_from_training_and_unknown_category_works(self) -> None:
        X = applications()
        pipeline = make_pipeline(LogisticRegression()).fit(X, [0, 0, 1, 1])
        preprocess = pipeline["preprocess"]
        imputer = preprocess.named_transformers_["numeric"]["impute"]
        encoder = preprocess.named_transformers_["category"]["one_hot"]
        self.assertEqual(imputer.statistics_[0], 57_500)
        self.assertEqual(imputer.statistics_[1], 5)
        unseen = X.iloc[[0]].assign(annual_income=300_000, employment_type="new category", loan_type=None)
        self.assertEqual(pipeline.predict_proba(unseen).shape, (1, 2))
        self.assertNotIn("new category", encoder.categories_[0])
        self.assertEqual(imputer.statistics_[0], 57_500)


class DatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.data = Path(temp.name)
        pd.DataFrame({"customer_ref": [1, 2], "default": [0, 1]}).to_csv(self.data / LABELS, index=False)
        pd.DataFrame({
            "cust_id": [2, 1], "annual_income": [45_000, 70_000], "employment_length": [5, 10],
            "employment_type": ["part time", "full time"],
        }).to_csv(self.data / DEMOGRAPHICS, index=False)
        pd.DataFrame({
            "cust_num": [1, 2], "existing_monthly_debt": [200, 100], "credit_utilization": [0.3, 0.2],
            "revolving_balance": [2000, 1500],
        }).to_json(self.data / FINANCIALS, orient="records", lines=True)
        pd.DataFrame({
            "customer_id": [2, 1], "loan_amount": [5000, 10000], "loan_type": ["cc", "personal"],
        }).to_excel(self.data / LOANS, index=False, engine="openpyxl")

    def test_sources_join_by_id_and_exclude_ids_from_features(self) -> None:
        X, y = load_dataset(self.data)
        self.assertEqual(tuple(X), FEATURES)
        self.assertEqual(X.loc[1, "annual_income"], 70_000)
        self.assertEqual(X.loc[2, "loan_type"], "credit card")
        self.assertEqual(y.tolist(), [0, 1])

    def test_rejects_invalid_labels_and_bad_customer_joins(self) -> None:
        for keys, labels, message in (
            ([1, 2], [0, 2], "binary labels"),
            ([1, 1], [0, 1], "duplicate customer IDs"),
            ([1, 3], [0, 1], "do not match labels"),
        ):
            with self.subTest(keys=keys, labels=labels):
                pd.DataFrame({"customer_ref": keys, "default": labels}).to_csv(self.data / LABELS, index=False)
                with self.assertRaisesRegex(ValueError, message):
                    load_dataset(self.data)

    def test_split_is_disjoint_stratified_and_repeatable(self) -> None:
        X = pd.DataFrame({"x": range(500)})
        y = pd.Series([0] * 450 + [1] * 50)
        config = ExperimentConfig.from_toml(Path("experiment.toml"))
        first = split_dataset(X, y, config)
        second = split_dataset(X, y, config)
        sets = []
        for name, (frame, target) in first.items():
            self.assertEqual(target.mean(), 0.1)
            self.assertTrue(frame.index.equals(second[name][0].index))
            sets.append(set(frame.index))
        self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
        self.assertEqual(set.union(*sets), set(X.index))
