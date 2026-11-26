"""Assemble source tables and enforce the shared feature contract."""

from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import ExperimentConfig

TARGET = "default"
NUMERIC = (
    "annual_income", "employment_length", "existing_monthly_debt",
    "credit_utilization", "revolving_balance", "loan_amount",
)
CATEGORICAL = ("employment_type", "loan_type")
FEATURES = NUMERIC + CATEGORICAL

LABELS = "application_metadata (2).csv"
DEMOGRAPHICS = "demographics.csv"
FINANCIALS = "financial_ratios.jsonl"
LOANS = "loan_details.xlsx"
SOURCE_FILES = (LABELS, DEMOGRAPHICS, FINANCIALS, LOANS)

MONEY = {"annual_income", "existing_monthly_debt", "revolving_balance", "loan_amount"}
POSITIVE = {"annual_income", "loan_amount"}
ALIASES = {
    "employment_type": {
        "fulltime": "full time", "ft": "full time", "pt": "part time",
        "self emp": "self employed", "contractor": "contract",
    },
    "loan_type": {
        "personal loan": "personal", "home loan": "mortgage",
        "creditcard": "credit card", "cc": "credit card",
    },
}
NUMBER_PATTERN = r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
MONEY_PATTERN = r"[+-]?\$?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"


def _reject_values(name: str, invalid: pd.Series, condition: str) -> None:
    if invalid.any():
        first_rows = (np.flatnonzero(invalid.to_numpy())[:5] + 1).tolist()
        raise ValueError(f"{name} {condition}; affected row positions include {first_rows}")


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return typed features in schema order, allowing blank and unknown categories."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Provide at least one row as a pandas DataFrame")
    if not frame.columns.is_unique:
        raise ValueError("Duplicate feature names are not allowed")
    missing = sorted(set(FEATURES) - set(frame.columns))
    extra = sorted(set(frame.columns) - set(FEATURES), key=str)
    if missing or extra:
        raise ValueError(f"Feature schema mismatch; missing {missing}, unexpected {extra}")

    clean = pd.DataFrame(index=frame.index)
    for name in NUMERIC:
        values = frame[name]
        if pd.api.types.is_numeric_dtype(values) and values.dtype.kind in "iuf":
            numbers = values.astype("float64")
        else:
            strings = values.astype("string").str.strip().replace("", pd.NA)
            valid = strings.str.fullmatch(NUMBER_PATTERN, na=False)
            if name in MONEY:
                valid |= strings.str.fullmatch(MONEY_PATTERN, na=False)
            _reject_values(name, strings.notna() & ~valid, "must contain numeric values or blanks")
            numbers = pd.to_numeric(
                strings.str.replace(r"[,$]", "", regex=True), errors="coerce"
            ).astype("float64")
            _reject_values(name, strings.notna() & numbers.isna(), "contains an unparseable number")
        invalid = numbers.notna() & (~np.isfinite(numbers) | (numbers < 0))
        if name in POSITIVE:
            invalid |= numbers == 0
        if name == "credit_utilization":
            invalid |= numbers > 1
        _reject_values(name, invalid, "contains a value outside its allowed range")
        clean[name] = numbers

    for name in CATEGORICAL:
        values = frame[name]
        non_text = values.notna() & ~values.map(lambda value: isinstance(value, str))
        _reject_values(name, non_text, "must contain text or blanks")
        normalized = (
            values.astype("string").str.strip().str.lower()
            .str.replace(r"[\s_-]+", " ", regex=True).str.strip()
            .replace(ALIASES[name]).replace("", pd.NA)
        )
        clean[name] = normalized.astype(object).where(normalized.notna(), np.nan)
    _reject_values("Features", clean.isna().all(axis=1), "must include at least one observed value")
    return clean


def _indexed(frame: pd.DataFrame, key: str, source: str) -> pd.DataFrame:
    ids = pd.to_numeric(frame[key], errors="coerce")
    if ids.isna().any() or (ids <= 0).any() or (ids % 1 != 0).any():
        raise ValueError(f"{source} contains an invalid or missing {key}")
    ids = ids.astype("int64")
    if not ids.is_unique:
        raise ValueError(f"{source} has duplicate customer IDs in {key}")
    return frame.drop(columns=key).set_index(ids.rename("customer_id")).sort_index()


def load_dataset(data_dir: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Validate one-to-one customer joins and return features and binary labels."""
    labels = _indexed(
        pd.read_csv(data_dir / LABELS, usecols=["customer_ref", TARGET]), "customer_ref", LABELS
    )
    demographics = _indexed(
        pd.read_csv(
            data_dir / DEMOGRAPHICS,
            usecols=["cust_id", "annual_income", "employment_length", "employment_type"],
        ),
        "cust_id", DEMOGRAPHICS,
    )
    financials = _indexed(
        pd.read_json(data_dir / FINANCIALS, lines=True, precise_float=True).loc[
            :, ["cust_num", "existing_monthly_debt", "credit_utilization", "revolving_balance"]
        ],
        "cust_num", FINANCIALS,
    )
    loans = _indexed(
        pd.read_excel(
            data_dir / LOANS, engine="openpyxl", sheet_name=0,
            usecols=["customer_id", "loan_amount", "loan_type"],
        ),
        "customer_id", LOANS,
    )
    y = pd.to_numeric(labels[TARGET], errors="coerce")
    if not y.isin([0, 1]).all() or y.nunique() != 2:
        raise ValueError(f"{LABELS} must contain both binary labels 0 and 1 with no missing labels")
    for source, table in zip((DEMOGRAPHICS, FINANCIALS, LOANS), (demographics, financials, loans)):
        if not table.index.equals(y.index):
            missing = len(y.index.difference(table.index))
            extra = len(table.index.difference(y.index))
            raise ValueError(f"{source} customer IDs do not match labels ({missing} missing, {extra} extra)")

    X = validate_features(pd.concat([demographics, financials, loans], axis=1))
    if X.duplicated().any():
        raise ValueError("Identical predictor rows require review before customer-level splitting")
    return X, y.astype("int8")


def source_fingerprints(data_dir: Path) -> dict[str, str]:
    """Return SHA-256 fingerprints for the four training inputs."""
    result = {}
    for name in SOURCE_FILES:
        with (data_dir / name).open("rb") as file:
            result[name] = file_digest(file, "sha256").hexdigest()
    return result


def split_dataset(
    X: pd.DataFrame, y: pd.Series, config: ExperimentConfig
) -> dict[str, tuple[pd.DataFrame, pd.Series]]:
    """Make stable, disjoint stratified partitions keyed by customer."""
    if not X.index.is_unique or not X.index.equals(y.index):
        raise ValueError("Predictors and labels must share the same unique customer index")
    develop, test = train_test_split(
        X.index.to_numpy(), test_size=config.test_fraction, stratify=y, random_state=config.seed
    )
    train, validation = train_test_split(
        develop, test_size=config.validation_fraction / (1 - config.test_fraction),
        stratify=y.loc[develop], random_state=config.seed,
    )
    splits = {name: (X.loc[ids], y.loc[ids]) for name, ids in (
        ("train", train), ("validation", validation), ("test", test),
    )}
    for name, (_, target) in splits.items():
        counts = target.value_counts().reindex([0, 1], fill_value=0)
        minimum = config.cv_folds if name == "train" else 1
        if counts.min() < minimum:
            raise ValueError(f"{name} needs at least {minimum} examples of each class")
    return splits
