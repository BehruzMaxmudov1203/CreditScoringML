"""Model bundle versioning, compatibility checks, and output validation."""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

from credit_scoring.artifacts import ARTIFACT_VERSION, ModelArtifact, load_artifact
from credit_scoring.data import FEATURES
from credit_scoring.models import make_pipeline
from fixtures import applications


def fitted_artifact(labels: list[int] | None = None) -> ModelArtifact:
    pipeline = make_pipeline(LogisticRegression()).fit(applications(), labels or [0, 0, 1, 1])
    return ModelArtifact(pipeline, "logistic_regression", "raw", 0.3)


class ArtifactTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "model.joblib"

    def assert_rejected(self, content: object, message: str) -> None:
        joblib.dump(content, self.path)
        with self.assertRaisesRegex(ValueError, message):
            load_artifact(self.path)

    def test_current_bundle_loads(self) -> None:
        joblib.dump(fitted_artifact(), self.path)
        artifact = load_artifact(self.path)
        self.assertEqual(artifact.format_version, ARTIFACT_VERSION)
        self.assertEqual(list(artifact.estimator.feature_names_in_), list(FEATURES))

    def test_rejects_other_format_versions(self) -> None:
        for version in (ARTIFACT_VERSION - 1, ARTIFACT_VERSION + 1):
            with self.subTest(version=version):
                self.assert_rejected(replace(fitted_artifact(), format_version=version), "Unsupported model artifact format")

    def test_rejects_bundles_from_another_scikit_learn_version(self) -> None:
        self.assert_rejected(replace(fitted_artifact(), sklearn_version="0.0.1"), "scikit-learn 0.0.1")

    def test_rejects_objects_that_are_not_bundles(self) -> None:
        self.assert_rejected({"threshold": 0.3}, "does not contain a ModelArtifact")
        self.assert_rejected(fitted_artifact().estimator, "does not contain a ModelArtifact")

    def test_rejects_unreadable_files(self) -> None:
        for content in (b"", b"not a pickle", b"\x80\x05\x95"):
            with self.subTest(content=content):
                self.path.write_bytes(content)
                with self.assertRaisesRegex(ValueError, "not a readable model bundle"):
                    load_artifact(self.path)
        with self.assertRaises(FileNotFoundError):
            load_artifact(self.path.with_name("missing.joblib"))

    def test_rejects_feature_schema_drift(self) -> None:
        artifact = fitted_artifact()
        legacy = np.array(list(FEATURES[:-1]) + ["account_status_code_te"], dtype=object)
        artifact.estimator[0].feature_names_in_ = legacy
        self.assert_rejected(artifact, "account_status_code_te")

    def test_rejects_wrong_class_mapping(self) -> None:
        self.assert_rejected(fitted_artifact([0, 0, 2, 2]), "class mapping")

    def test_rejects_tampered_threshold(self) -> None:
        artifact = fitted_artifact()
        object.__setattr__(artifact, "threshold", 1.5)
        self.assert_rejected(artifact, "invalid threshold")

    def test_construction_validates_threshold_and_calibration(self) -> None:
        estimator = fitted_artifact().estimator
        for threshold in (-0.1, 1.1, float("nan"), float("inf")):
            with self.subTest(threshold=threshold):
                with self.assertRaisesRegex(ValueError, "threshold"):
                    ModelArtifact(estimator, "logistic_regression", "raw", threshold)
        with self.assertRaisesRegex(ValueError, "calibration"):
            ModelArtifact(estimator, "logistic_regression", "isotonic", 0.3)

    def test_prediction_rejects_invalid_probabilities(self) -> None:
        class Broken:
            classes_ = np.array([0, 1])

            def predict_proba(self, frame):
                return np.column_stack([np.full(len(frame), -0.5), np.full(len(frame), 1.5)])

        with self.assertRaisesRegex(ValueError, "outside"):
            ModelArtifact(Broken(), "broken", "raw", 0.3).predict(applications())


if __name__ == "__main__":
    unittest.main()
