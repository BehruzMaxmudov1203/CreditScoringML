"""Print a schema and quality audit of the bundled tables as JSON."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import DEMOGRAPHICS, FINANCIALS, LABELS, LOANS, TARGET, load_dataset, source_fingerprints

CUSTOMER_KEYS = {
    DEMOGRAPHICS: "cust_id",
    FINANCIALS: "cust_num",
    LABELS: "customer_ref",
    LOANS: "customer_id",
    "merged.csv": "id",
}


def describe_table(frame: pd.DataFrame, key: str | None) -> dict:
    """Summarize dimensions, missingness, uniqueness, and class balance."""
    info = {
        "rows": len(frame),
        "columns": frame.columns.tolist(),
        "missing": {col: int(count) for col, count in frame.isna().sum().items() if count},
        "duplicate_rows": int(frame.duplicated().sum()),
        "nonfinite_observed_numeric_values": {
            col: int(np.isinf(values).sum())
            for col, values in frame.select_dtypes(include="number").items() if np.isinf(values).any()
        },
    }
    if key is not None:
        info["unique_nonmissing_customer_keys"] = int(frame[key].nunique())
    if TARGET in frame:
        info["class_counts"] = {
            str(label): int(count) for label, count in frame[TARGET].value_counts(dropna=False).items()
        }
    return info


def audit(data_dir: Path) -> dict:
    """Inventory bundled tables and verify the target-derived encoding in merged.csv."""
    inventory = {}
    for path in sorted(data_dir.iterdir()):
        match path.suffix:
            case ".csv":
                frame = pd.read_csv(path, low_memory=False)
            case ".jsonl":
                frame = pd.read_json(path, lines=True, precise_float=True)
            case ".xlsx":
                frame = pd.read_excel(path, engine="openpyxl", sheet_name=0)
            case _:
                continue
        inventory[path.name] = describe_table(frame, CUSTOMER_KEYS.get(path.name))

    with (data_dir / "merged.csv").open(newline="", encoding="utf-8") as file:
        header = next(csv.reader(file))
    merged = pd.read_csv(data_dir / "merged.csv", low_memory=False)
    account = pd.read_csv(data_dir / LABELS, usecols=["customer_ref", TARGET, "account_status_code"])
    matched = account.merge(
        merged[["id", TARGET, "account_status_code_te"]], left_on="customer_ref", right_on="id",
        suffixes=("_raw", "_merged"), validate="one_to_one",
    )
    default_rates = matched.groupby("account_status_code")["default_raw"].transform("mean")
    encoded_match = np.isclose(matched["account_status_code_te"], default_rates, rtol=0, atol=1e-14)
    X, y = load_dataset(data_dir)
    return {
        "tables": inventory,
        "legacy_merged": {
            "duplicate_header_names": sorted({name for name in header if header.count(name) > 1}),
            "duplicate_values_for_repeated_names": {
                col: merged[col].equals(merged[col.removesuffix(".1")])
                for col in merged if col.endswith(".1")
            },
            "all_missing_columns": merged.columns[merged.isna().all()].tolist(),
            "joined_label_rows": len(matched),
            "labels_matching": int(matched["default_raw"].eq(matched["default_merged"]).sum()),
            "rows_matching_global_status_default_rate": int(encoded_match.sum()),
        },
        "benchmark": {
            **describe_table(X.assign(default=y), key=None),
            "duplicate_predictor_rows": int(X.duplicated().sum()),
            "sha256": source_fingerprints(data_dir),
        },
    }


def main() -> None:
    """Write aggregate audit results to standard output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    try:
        print(json.dumps(audit(args.data_dir), indent=2))
    except (OSError, ValueError, KeyError, ImportError) as error:
        parser.exit(1, f"Audit failed: {error}\n")


if __name__ == "__main__":
    main()
