"""Versioned model bundles and batch scoring."""

from dataclasses import dataclass
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

ARTIFACT_VERSION = 1


@dataclass(frozen=True)
class ModelArtifact:
    """Fitted preprocessing, estimator, probability calibration, and alert rule."""

    estimator: Pipeline | CalibratedClassifierCV
    model_name: str
    calibration: str
    threshold: float
    format_version: int = ARTIFACT_VERSION
    sklearn_version: str = sklearn.__version__

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the default probability, flag, and threshold for each row."""
        probabilities = self.estimator.predict_proba(frame)[:, 1]
        return pd.DataFrame({
            "default_probability": probabilities,
            "flagged_for_review": (probabilities >= self.threshold).astype("int8"),
            "threshold": self.threshold,
        }, index=frame.index)


def load_artifact(path: Path) -> ModelArtifact:
    """Load a model bundle created locally in the pinned environment."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            artifact = joblib.load(path)
        except InconsistentVersionWarning as error:
            raise ValueError("Model was fitted with another scikit-learn version; retrain it") from error
    if not isinstance(artifact, ModelArtifact) or artifact.format_version != ARTIFACT_VERSION:
        raise ValueError("Unsupported model artifact format")
    if artifact.sklearn_version != sklearn.__version__:
        raise ValueError("Model was fitted with another scikit-learn version; retrain it")
    if not 0 <= artifact.threshold <= 1 or not np.array_equal(artifact.estimator.classes_, [0, 1]):
        raise ValueError("Model artifact has an invalid threshold or class mapping")
    return artifact
