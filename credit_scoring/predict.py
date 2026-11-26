"""Score application records from a CSV using a trusted local model bundle."""

import argparse
import csv
from pathlib import Path
import pickle
import sys

import pandas as pd

from .artifacts import load_artifact


def read_applications(path: Path) -> pd.DataFrame:
    """Read the feature header and enforce one complete CSV record per row."""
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="trusted model.joblib from training")
    parser.add_argument("--input", type=Path, required=True, help="CSV with the eight feature columns")
    parser.add_argument("--output", type=Path, help="new CSV to create (default: standard output)")
    args = parser.parse_args()
    try:
        predictions = load_artifact(args.model).predict(read_applications(args.input))
        if args.output is None:
            predictions.to_csv(sys.stdout, index=False)
        else:
            with args.output.open("x", encoding="utf-8", newline="") as file:
                predictions.to_csv(file, index=False)
    except (OSError, ValueError, csv.Error, pickle.UnpicklingError, EOFError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")


if __name__ == "__main__":
    main()
