"""Score application records from a CSV using a trusted local model bundle.

The input needs exactly the eight feature columns (in any order) and one record
per row. Output rows keep the input order. Research use only: the scores are not
validated for real lending decisions.
"""

import argparse
import csv
from pathlib import Path
import sys

import pandas as pd

from .artifacts import load_artifact


def read_applications(path: Path) -> pd.DataFrame:
    """Read the feature header and enforce one complete CSV record per row.

    Values stay as text here; type, range, and schema checks happen in
    ``credit_scoring.data.validate_features`` inside the fitted pipeline.
    """
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.reader(file, strict=True)
        header = next(reader, [])
        if not header:
            raise ValueError("Input CSV needs a feature header")
        records = []
        for record in reader:
            if not record:
                continue
            if len(record) != len(header):
                raise ValueError(f"CSV line {reader.line_num} has {len(record)} fields; expected {len(header)}")
            records.append(record)
    return pd.DataFrame(records, columns=header)


def main() -> None:
    """Score input records and write a CSV in the same row order."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", type=Path, required=True, help="trusted model.joblib from training")
    parser.add_argument("--input", type=Path, required=True, help="UTF-8 CSV with the eight feature columns")
    parser.add_argument("--output", type=Path, help="new CSV to create; never overwritten (default: standard output)")
    args = parser.parse_args()
    try:
        predictions = load_artifact(args.model).predict(read_applications(args.input))
        if args.output is None:
            predictions.to_csv(sys.stdout, index=False)
        else:
            with args.output.open("x", encoding="utf-8", newline="") as file:
                predictions.to_csv(file, index=False)
    except (OSError, ValueError, csv.Error) as error:
        parser.exit(1, f"Prediction failed: {error}\n")


if __name__ == "__main__":
    main()
