"""Regression coverage for data boundaries and preprocessing."""

from tempfile import TemporaryDirectory
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from credit_scoring.data import DEMOGRAPHICS, FEATURES, FINANCIALS, LABELS, LOANS
from credit_scoring.data import load_dataset, split_dataset, validate_features
from credit_scoring.config import ExperimentConfig
from credit_scoring.models import make_pipeline
from fixtures import ROOT, applications, typed_features

# Every raw spelling present in the bundled source files (see data/README.md).
BUNDLED_SPELLINGS = {
    "employment_type": {
        "full time": ["Full-time", "Full Time", "FULL_TIME", "Fulltime", "FT"],
        "self employed": ["SELF_EMPLOYED", "Self Emp", "Self Employed", "Self-employed"],
        "part time": ["PART_TIME", "Part-time", "PT", "Part Time"],
        "contract": ["Contractor", "CONTRACT", "Contract"],
    },
    "loan_type": {
        "personal": ["Personal", "Personal Loan", "personal", "PERSONAL"],
        "mortgage": ["Mortgage", "Home Loan", "MORTGAGE", "mortgage"],
        "credit card": ["Credit Card", "CreditCard", "credit card", "CC"],
    },
}


class FeatureValidationTests(unittest.TestCase):
    def test_normalizes_values_and_preserves_missingness(self) -> None:
        clean = validate_features(applications().iloc[:, ::-1])
        self.assertEqual(tuple(clean), FEATURES)
        self.assertEqual(clean.loc[0, "annual_income"], 40_000)
        self.assertEqual(clean.loc[0, "employment_type"], clean.loc[1, "employment_type"])
        self.assertEqual(clean.loc[0, "loan_type"], "personal")
        self.assertEqual(clean.loc[3, "employment_type"], "self employed")
        self.assertTrue(np.isnan(clean.loc[1, "employment_length"]))

    def test_every_bundled_category_spelling_maps_to_one_canonical_level(self) -> None:
        for column, levels in BUNDLED_SPELLINGS.items():
            for canonical, spellings in levels.items():
                with self.subTest(column=column, canonical=canonical):
                    frame = pd.concat([applications().iloc[[0]]] * len(spellings), ignore_index=True)
                    frame[column] = spellings
                    self.assertEqual(set(validate_features(frame)[column]), {canonical})

    def test_blank_and_whitespace_cells_become_missing(self) -> None:
        inputs = applications().astype(object)
        inputs.loc[0, "employment_length"] = "   "
        inputs.loc[1, "loan_type"] = ""
        inputs.loc[2, "revolving_balance"] = None
        clean = validate_features(inputs)
        self.assertTrue(np.isnan(clean.loc[0, "employment_length"]))
        self.assertTrue(pd.isna(clean.loc[1, "loan_type"]))
        self.assertTrue(np.isnan(clean.loc[2, "revolving_balance"]))

    def test_rejects_missing_unexpected_or_duplicate_columns(self) -> None:
        inputs = applications()
        with self.assertRaisesRegex(ValueError, "Feature schema mismatch"):
            validate_features(inputs.drop(columns="annual_income"))
        with self.assertRaisesRegex(ValueError, r"unexpected \['customer_id'\]"):
            validate_features(inputs.assign(customer_id=1))
        with self.assertRaisesRegex(ValueError, "Duplicate feature names"):
            validate_features(pd.concat([inputs, inputs[["annual_income"]]], axis=1))

    def test_rejects_malformed_out_of_range_and_empty_inputs(self) -> None:
        for column, value in (
            ("annual_income", "1,2"), ("loan_amount", 0), ("credit_utilization", 1.01),
            ("revolving_balance", float("inf")), ("employment_length", True), ("loan_type", 17),
            ("employment_length", "nan"), ("employment_length", "inf"), ("existing_monthly_debt", -1),
            ("existing_monthly_debt", "$-5"), ("credit_utilization", "$0.5"), ("annual_income", "12 000"),
        ):
            with self.subTest(column=column, value=value):
                inputs = applications()
                inputs[column] = inputs[column].astype(object)
                inputs.loc[0, column] = value
                with self.assertRaisesRegex(ValueError, column):
                    validate_features(inputs)
        with self.assertRaisesRegex(ValueError, "at least one observed"):
            validate_features(pd.DataFrame([{name: None for name in FEATURES}]))
        with self.assertRaisesRegex(ValueError, "at least one row"):
            validate_features(applications().iloc[:0])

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

    def test_scaling_uses_training_rows_only(self) -> None:
        X = typed_features(200)
        train, scored = X.iloc[:150], X.iloc[150:].assign(annual_income=10_000_000.0)
        pipeline = make_pipeline(LogisticRegression()).fit(train, np.arange(150) % 2)
        before = pipeline["preprocess"].named_transformers_["numeric"]["scale"].mean_.copy()
        pipeline.predict_proba(scored)
        scaler = pipeline["preprocess"].named_transformers_["numeric"]["scale"]
        np.testing.assert_array_equal(scaler.mean_, before)
        expected = train[list(FEATURES[:6])].fillna(train[list(FEATURES[:6])].median()).mean().to_numpy()
        np.testing.assert_allclose(scaler.mean_, expected)

    def test_unknown_and_missing_categories_share_the_all_zero_encoding(self) -> None:
        X = typed_features(200)
        pipeline = make_pipeline(LogisticRegression()).fit(X, np.arange(200) % 2)
        row = X.iloc[[0]]
        encoded = {
            label: pipeline["preprocess"].transform(validate_features(row.assign(loan_type=value)))
            for label, value in (("unknown", "boat loan"), ("missing", None))
        }
        names = pipeline["preprocess"].get_feature_names_out()
        loan_columns = [i for i, name in enumerate(names) if name.startswith("category__loan_type_")]
        for label, matrix in encoded.items():
            with self.subTest(label=label):
                self.assertEqual(matrix[0, loan_columns].sum(), 0)
        np.testing.assert_array_equal(encoded["unknown"], encoded["missing"])

    def test_column_order_does_not_change_predictions(self) -> None:
        X = typed_features(200)
        pipeline = make_pipeline(LogisticRegression()).fit(X, np.arange(200) % 2)
        shuffled = X[list(np.random.default_rng(3).permutation(FEATURES))]
        np.testing.assert_array_equal(pipeline.predict_proba(X), pipeline.predict_proba(shuffled))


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
            ([1, 2], [0, None], "binary labels"),
            ([1, 2], ["no", "yes"], "binary labels"),
            ([1, 2], [1, 1], "binary labels"),
            ([1, 1], [0, 1], "duplicate customer IDs"),
            ([1, 3], [0, 1], "do not match labels"),
            ([1, None], [0, 1], "invalid or missing customer_ref"),
        ):
            with self.subTest(keys=keys, labels=labels):
                pd.DataFrame({"customer_ref": keys, "default": labels}).to_csv(self.data / LABELS, index=False)
                with self.assertRaisesRegex(ValueError, message):
                    load_dataset(self.data)

    def test_split_is_disjoint_stratified_and_repeatable(self) -> None:
        X = pd.DataFrame({"x": range(500)})
        y = pd.Series([0] * 450 + [1] * 50)
        config = ExperimentConfig.from_toml(ROOT / "experiment.toml")
        first = split_dataset(X, y, config)
        second = split_dataset(X, y, config)
        sets = []
        for name, (frame, target) in first.items():
            self.assertEqual(target.mean(), 0.1)
            self.assertTrue(frame.index.equals(second[name][0].index))
            sets.append(set(frame.index))
        self.assertEqual(sum(map(len, sets)), len(set.union(*sets)))
        self.assertEqual(set.union(*sets), set(X.index))
        self.assertEqual([len(first[name][1]) for name in ("train", "validation", "test")], [300, 100, 100])

    def test_split_rejects_misaligned_labels(self) -> None:
        X = pd.DataFrame({"x": range(10)})
        with self.assertRaisesRegex(ValueError, "same unique customer index"):
            split_dataset(X, pd.Series([0, 1] * 5, index=range(1, 11)), ExperimentConfig.from_toml(ROOT / "experiment.toml"))


if __name__ == "__main__":
    unittest.main()
