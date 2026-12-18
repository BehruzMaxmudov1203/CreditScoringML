"""Command-line error handling: clear messages, exit status 1, and no overwrites."""

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import joblib
from sklearn.linear_model import LogisticRegression

from credit_scoring.artifacts import ModelArtifact
from credit_scoring.models import make_pipeline
from fixtures import EXAMPLES, ROOT, applications


def run(module: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", f"credit_scoring.{module}", *args],
        capture_output=True, text=True, cwd=ROOT,
    )


class PredictCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        self.model = self.dir / "model.joblib"
        pipeline = make_pipeline(LogisticRegression()).fit(applications(), [0, 0, 1, 1])
        joblib.dump(ModelArtifact(pipeline, "logistic_regression", "raw", 0.3), self.model)

    def predict(self, csv_text: str) -> subprocess.CompletedProcess:
        path = self.dir / "input.csv"
        path.write_text(csv_text, encoding="utf-8")
        return run("predict", "--model", str(self.model), "--input", str(path))

    def assert_fails(self, result: subprocess.CompletedProcess, message: str) -> None:
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertIn("Prediction failed", result.stderr)
        self.assertIn(message, result.stderr)
        self.assertNotIn("Traceback", result.stderr)

    def test_scores_to_standard_output(self) -> None:
        result = run("predict", "--model", str(self.model), "--input", str(EXAMPLES))
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines()[0], "default_probability,flagged_for_review,threshold")
        self.assertEqual(len(result.stdout.splitlines()), 4)

    def test_reports_invalid_values_with_the_column_name(self) -> None:
        header = EXAMPLES.read_text(encoding="utf-8").splitlines()[0]
        self.assert_fails(self.predict(f"{header}\n62000,4.5,500,1.7,8000,14000,Full-time,Personal\n"),
                          "credit_utilization")
        self.assert_fails(self.predict(f"{header}\n62000,4.5,500,0.2,8000,-1,Full-time,Personal\n"), "loan_amount")
        self.assert_fails(self.predict(f"{header}\n62000,four,500,0.2,8000,100,Full-time,Personal\n"),
                          "employment_length")
        self.assert_fails(self.predict(f"{header}\n,,,,,,,\n"), "at least one observed value")

    def test_reports_schema_and_shape_errors(self) -> None:
        self.assert_fails(self.predict("annual_income,loan_amount\n1,2\n"), "Feature schema mismatch")
        header = EXAMPLES.read_text(encoding="utf-8").splitlines()[0]
        self.assert_fails(self.predict(f"{header}\n1,2,3\n"), "expected 8")
        self.assert_fails(self.predict(f"{header}\n"), "at least one row")

    def test_reports_missing_or_unreadable_files(self) -> None:
        self.assert_fails(run("predict", "--model", str(self.model), "--input", str(self.dir / "none.csv")),
                          "No such file")
        bad_model = self.dir / "bad.joblib"
        bad_model.write_text("not a model", encoding="utf-8")
        self.assert_fails(run("predict", "--model", str(bad_model), "--input", str(EXAMPLES)),
                          "not a readable model bundle")

    def test_never_overwrites_an_existing_output(self) -> None:
        output = self.dir / "scores.csv"
        output.write_text("keep me\n", encoding="utf-8")
        result = run("predict", "--model", str(self.model), "--input", str(EXAMPLES), "--output", str(output))
        self.assert_fails(result, "File exists")
        self.assertEqual(output.read_text(encoding="utf-8"), "keep me\n")

    def test_requires_model_and_input_arguments(self) -> None:
        result = run("predict", "--input", str(EXAMPLES))
        self.assertEqual(result.returncode, 2)
        self.assertIn("--model", result.stderr)


class TrainingCommandTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)

    def test_refuses_to_reuse_an_output_directory(self) -> None:
        result = run("train", "--output-dir", str(self.dir))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Output already exists", result.stderr)

    def test_reports_invalid_configuration(self) -> None:
        config = self.dir / "bad.toml"
        for text, message in (
            ("[experiment]\nseed = 42\n", "missing keys"),
            ((ROOT / "experiment.toml").read_text(encoding="utf-8").replace("threshold_beta = 2.0", "threshold_beta = true"),
             "threshold_beta must be a finite number"),
        ):
            with self.subTest(message=message):
                config.write_text(text, encoding="utf-8")
                result = run("train", "--config", str(config), "--output-dir", str(self.dir / "run"))
                self.assertEqual(result.returncode, 1)
                self.assertIn(message, result.stderr)
                self.assertFalse((self.dir / "run").exists())


class ValidationCommandTests(unittest.TestCase):
    def test_reports_a_missing_reference_run(self) -> None:
        with TemporaryDirectory() as temp:
            result = run("validate", "--reference-metrics", str(Path(temp) / "metrics.json"),
                         "--output-dir", str(Path(temp) / "out"))
        self.assertEqual(result.returncode, 1)
        self.assertIn("Validation failed", result.stderr)


if __name__ == "__main__":
    unittest.main()
