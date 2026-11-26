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
from sklearn.metrics import fbeta_score

from credit_scoring.artifacts import ModelArtifact, load_artifact
from credit_scoring.evaluation import choose_threshold
from credit_scoring.models import make_pipeline
from credit_scoring.predict import read_applications
from test_preprocessing import applications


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

    def test_prediction_command_works_with_a_persisted_pipeline(self) -> None:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "model.joblib"
            output = Path(temp) / "predictions.csv"
            X = applications()
            pipeline = make_pipeline(LogisticRegression()).fit(X, [0, 0, 1, 1])
            joblib.dump(ModelArtifact(pipeline, "logistic_regression", "raw", 0.3), path)
            subprocess.run([
                sys.executable, "-m", "credit_scoring.predict", "--model", str(path),
                "--input", "examples/applications.csv", "--output", str(output),
            ], check=True, capture_output=True, text=True)
            actual = pd.read_csv(output)
            expected = load_artifact(path).predict(read_applications(Path("examples/applications.csv")))
            assert_frame_equal(actual, expected, check_dtype=False)

    def test_csv_reader_rejects_wrong_field_count(self) -> None:
        with TemporaryDirectory() as temp:
            path = Path(temp) / "bad.csv"
            path.write_text("one,two\nx,y,z\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "expected 2"):
                read_applications(path)

    def test_threshold_maximizes_f_beta(self) -> None:
        y = pd.Series([0, 0, 1, 0, 1])
        probabilities = np.array([0.05, 0.1, 0.2, 0.3, 0.8])
        threshold = choose_threshold(y, probabilities, beta=2)
        score = fbeta_score(y, probabilities >= threshold, beta=2)
        self.assertEqual(threshold, 0.2)
        self.assertEqual(score, max(fbeta_score(y, probabilities >= p, beta=2) for p in probabilities))
