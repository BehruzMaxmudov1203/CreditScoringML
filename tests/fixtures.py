"""Shared test fixtures: hand-made applications and synthetic source tables.

Nothing here is drawn from the bundled data. The synthetic tables only mimic the
file formats (currency strings, spelling variants, blanks) so that the full
pipeline can be exercised quickly.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from credit_scoring.config import ExperimentConfig
from credit_scoring.data import DEMOGRAPHICS, FEATURES, FINANCIALS, LABELS, LOANS

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples" / "applications.csv"

# Smallest settings that the configuration accepts, to keep end-to-end tests fast.
FAST_CONFIG = ExperimentConfig(
    seed=7, validation_fraction=0.2, test_fraction=0.2, cv_folds=2,
    threshold_beta=2.0, permutation_repeats=2, bootstrap_repeats=100,
)


def applications() -> pd.DataFrame:
    """Small fixture with a missing numeric, category aliases, and currency text."""
    return pd.DataFrame([
        ["$40,000", 3, 200, 0.32, 1700, 5000, "FULL_TIME", "Personal Loan"],
        [50_000, None, 300, 0.26, 2000, 6000, "Full-time", "personal"],
        [65_000, 5, 320, 0.72, 2400, 7000, "PT", "Credit Card"],
        [80_000, 7, 340, 0.81, 3100, 8000, "Self Emp", "CC"],
    ], columns=list(FEATURES))


def typed_features(rows: int = 400, seed: int = 0) -> pd.DataFrame:
    """Return clean, typed features in schema order with some missing values."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "annual_income": rng.integers(200, 1_200, rows) * 100.0,
        "employment_length": rng.uniform(0, 20, rows).round(1),
        "existing_monthly_debt": rng.uniform(80, 3_000, rows).round(2),
        "credit_utilization": rng.uniform(0.01, 1, rows).round(3),
        "revolving_balance": rng.uniform(800, 90_000, rows).round(1),
        "loan_amount": rng.integers(5, 600, rows) * 100.0,
        "employment_type": rng.choice(["full time", "part time", "self employed", "contract"], rows),
        "loan_type": rng.choice(["personal", "mortgage", "credit card"], rows),
    }, index=pd.RangeIndex(10_000, 10_000 + rows, name="customer_id"))
    frame.loc[frame.sample(frac=0.05, random_state=seed).index, "employment_length"] = np.nan
    frame.loc[frame.sample(frac=0.03, random_state=seed + 1).index, "revolving_balance"] = np.nan
    frame[["employment_type", "loan_type"]] = frame[["employment_type", "loan_type"]].astype(object)
    return frame


def synthetic_labels(X: pd.DataFrame, seed: int = 0) -> pd.Series:
    """Draw labels from a known logistic signal (lower income, higher utilization: more defaults)."""
    rng = np.random.default_rng(seed + 100)
    income = (X["annual_income"] - X["annual_income"].mean()) / X["annual_income"].std()
    logit = -1.6 - 1.1 * income + 1.5 * (X["credit_utilization"] - 0.5) + 0.6 * X["loan_type"].eq("personal")
    return pd.Series((rng.uniform(size=len(X)) < 1 / (1 + np.exp(-logit))).astype(int), index=X.index, name="default")


def write_sources(directory: Path, X: pd.DataFrame, y: pd.Series) -> None:
    """Write the four source tables in their bundled formats, each in a different row order."""
    ids = X.index.to_numpy()
    rng = np.random.default_rng(1)
    money = lambda values: [f"${v:,.2f}" if i % 2 else f"{v:.2f}" for i, v in enumerate(values)]
    pd.DataFrame({"customer_ref": ids, "default": y.to_numpy()}).to_csv(directory / LABELS, index=False)
    employment_spelling = {"full time": "Full-time", "part time": "PT", "self employed": "SELF_EMPLOYED", "contract": "Contractor"}
    pd.DataFrame({
        "cust_id": ids, "annual_income": money(X["annual_income"]),
        "employment_length": X["employment_length"],
        "employment_type": X["employment_type"].map(employment_spelling),
    }).sample(frac=1, random_state=rng.integers(1_000)).to_csv(directory / DEMOGRAPHICS, index=False)
    revolving = [None if np.isnan(v) else s for v, s in zip(X["revolving_balance"], money(X["revolving_balance"].fillna(0)))]
    pd.DataFrame({
        "cust_num": ids, "existing_monthly_debt": money(X["existing_monthly_debt"]),
        "credit_utilization": X["credit_utilization"], "revolving_balance": revolving,
    }).sample(frac=1, random_state=rng.integers(1_000)).to_json(directory / FINANCIALS, orient="records", lines=True)
    loan_spelling = {"personal": "Personal Loan", "mortgage": "Home Loan", "credit card": "CC"}
    pd.DataFrame({
        "customer_id": ids, "loan_amount": money(X["loan_amount"]),
        "loan_type": X["loan_type"].map(loan_spelling),
    }).sample(frac=1, random_state=rng.integers(1_000)).to_excel(directory / LOANS, index=False, engine="openpyxl")
