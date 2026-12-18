"""Versioned model bundles and batch scoring.

A bundle is a pickled ``ModelArtifact``. Its fields are part of the on-disk
format: changing, adding, or removing a field requires incrementing
``ARTIFACT_VERSION`` so that older bundles are rejected instead of misread.
Bundles are pickles, so load only files you created or otherwise trust.
"""

from dataclasses import dataclass
import math
from pathlib import Path
import warnings

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.pipeline import Pipeline

from .data import FEATURES

ARTIFACT_VERSION = 1
CALIBRATIONS = ("raw", "sigmoid")


@dataclass(frozen=True)
class ModelArtifact:
    """Fitted preprocessing, estimator, probability calibration, and alert rule."""

    estimator: Pipeline | CalibratedClassifierCV
    model_name: str
    calibration: str
    threshold: float
    format_version: int = ARTIFACT_VERSION
    sklearn_version: str = sklearn.__version__

    def __post_init__(self) -> None:
        if not isinstance(self.threshold, (int, float)) or not math.isfinite(self.threshold) \
                or not 0 <= self.threshold <= 1:
            raise ValueError(f"threshold must be a probability in [0, 1], not {self.threshold!r}")
        if self.calibration not in CALIBRATIONS:
            raise ValueError(f"calibration must be one of {CALIBRATIONS}, not {self.calibration!r}")

    def predict(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Return the default probability, flag, and threshold for each row, in input order."""
        probabilities = self.estimator.predict_proba(frame)[:, 1]
        if not np.isfinite(probabilities).all() or probabilities.min() < 0 or probabilities.max() > 1:
            raise ValueError("Model returned probabilities outside [0, 1]; the bundle may be corrupt")
        return pd.DataFrame({
            "default_probability": probabilities,
            "flagged_for_review": (probabilities >= self.threshold).astype("int8"),
            "threshold": self.threshold,
        }, index=frame.index)


def load_artifact(path: Path) -> ModelArtifact:
    """Load a trusted model bundle and check that it is compatible with this code."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        try:
            artifact = joblib.load(path)
        except InconsistentVersionWarning as error:
            raise ValueError("Model was fitted with another scikit-learn version; retrain it") from error
        except OSError:
            raise
        except Exception as error:
            # Corrupt or foreign bytes can fail in many ways (UnpicklingError,
            # EOFError, struct.error, ImportError, ...); all mean the same thing here.
            raise ValueError(f"{path} is not a readable model bundle: {type(error).__name__}: {error}") from error
    if not isinstance(artifact, ModelArtifact):
        raise ValueError(f"{path} does not contain a ModelArtifact")
    if artifact.format_version != ARTIFACT_VERSION:
        raise ValueError(
            f"Unsupported model artifact format {artifact.format_version}; "
            f"this code reads format {ARTIFACT_VERSION}. Retrain the model."
        )
    if artifact.sklearn_version != sklearn.__version__:
        raise ValueError(
            f"Model was fitted with scikit-learn {artifact.sklearn_version}, but "
            f"{sklearn.__version__} is installed; retrain it or use the pinned environment"
        )
    if not 0 <= artifact.threshold <= 1 or not np.array_equal(artifact.estimator.classes_, [0, 1]):
        raise ValueError("Model artifact has an invalid threshold or class mapping")
    fitted_features = getattr(artifact.estimator, "feature_names_in_", None)
    if fitted_features is None or list(fitted_features) != list(FEATURES):
        raise ValueError(
            f"Model was fitted on features {None if fitted_features is None else list(fitted_features)}, "
            f"but this code expects {list(FEATURES)}; retrain the model"
        )
    return artifact
