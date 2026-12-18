"""Test persisted inference, CSV validation, and the alert threshold."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal
from sklearn.linear_model import LogisticRegression

from credit_scoring.artifacts import ModelArtifact, load_artifact
from credit_scoring.models import make_pipeline
from credit_scoring.predict import read_applications
from fixtures import EXAMPLES, ROOT, applications, typed_features


class PredictionTests(unittest.TestCase):
    def test_roundtrip_preserves_probabilities_row_order_and_threshold(self) -> None:
        X = applications().set_axis([12, 13, 15, 41])
        pipeline = make_pipeline(LogisticRegression()).fit(X, [0, 0, 1, 1])
        threshold = float(pipeline.predict_proba(X)[:, 1][0])
        artifact = ModelArtifact(pipeline, "logistic_regression", "raw", threshold)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.joblib"
            joblib.dump(artifact, path)
            restored = load_artifact(path)
            predictions = restored.predict(X.iloc[:, ::-1])
        assert_frame_equal(predictions, artifact.predict(X))
        self.assertTrue(predictions["default_probability"].between(0, 1).all())
        self.assertEqual(predictions.loc[12, "flagged_for_review"], 1)
        self.assertEqual(predictions.index.tolist(), [12, 13, 15, 41])
        with self.assertRaisesRegex(ValueError, "Feature schema mismatch"):
            restored.predict(X.assign(default=0))

    def test_outputs_are_probabilities_with_an_inclusive_flag(self) -> None:
        X = typed_features(300)
        pipeline = make_pipeline(LogisticRegression()).fit(X, (np.arange(300) % 3 == 0).astype(int))
        probabilities = pipeline.predict_proba(X)[:, 1]
        threshold = float(np.median(probabilities))
        predictions = ModelArtifact(pipeline, "logistic_regression", "raw", threshold).predict(X)
        self.assertEqual(list(predictions), ["default_probability", "flagged_for_review", "threshold"])
        np.testing.assert_array_equal(predictions["default_probability"], probabilities)
        self.assertTrue(predictions["default_probability"].between(0, 1).all())
        np.testing.assert_array_equal(predictions["flagged_for_review"], (probabilities >= threshold).astype(int))
        self.assertTrue((predictions["threshold"] == threshold).all())
        self.assertTrue(predictions.index.equals(X.index))

    def test_prediction_command_works_with_a_persisted_pipeline(self) -> None:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.joblib"
            output = Path(temp) / "predictions.csv"
            pipeline = make_pipeline(LogisticRegression()).fit(applications(), [0, 0, 1, 1])
            joblib.dump(ModelArtifact(pipeline, "logistic_regression", "raw", 0.3), path)
            subprocess.run([
                sys.executable, "-m", "credit_scoring.predict", "--model", str(path),
                "--input", str(EXAMPLES), "--output", str(output),
            ], check=True, capture_output=True, text=True, cwd=ROOT)
            actual = pd.read_csv(output)
            expected = load_artifact(path).predict(read_applications(EXAMPLES))
            assert_frame_equal(actual, expected, check_dtype=False)
            self.assertEqual(len(actual), 3)

    def test_csv_reader_rejects_wrong_field_count_and_missing_header(self) -> None:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            path.write_text("one,two\nx,y,z\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected 2"):
                read_applications(path)
            path.write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "header"):
                read_applications(path)

    def test_csv_reader_keeps_blank_cells_and_skips_blank_lines(self) -> None:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "input.csv"
            path.write_text("﻿a,b\n1,\n\n,2\n", encoding="utf-8")
            frame = read_applications(path)
        self.assertEqual(frame.to_dict("list"), {"a": ["1", ""], "b": ["", "2"]})


if __name__ == "__main__":
    unittest.main()
