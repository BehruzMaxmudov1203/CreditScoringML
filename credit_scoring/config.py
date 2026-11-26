"""Configuration for the fixed credit scoring benchmark protocol."""

from dataclasses import dataclass
from pathlib import Path
import tomllib


@dataclass(frozen=True)
class ExperimentConfig:
    """Seed, split proportions, and evaluation settings for a reference run."""

    seed: int
    validation_fraction: float
    test_fraction: float
    cv_folds: int
    threshold_beta: float
    permutation_repeats: int
    bootstrap_repeats: int

    def __post_init__(self) -> None:
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        if not (
            0 < self.validation_fraction < 1
            and 0 < self.test_fraction < 1
            and self.validation_fraction + self.test_fraction < 1
        ):
            raise ValueError("validation and test fractions must leave a nonempty training split")
        if not 0 < self.threshold_beta < float("inf"):
            raise ValueError("threshold_beta must be finite and positive")
        for name, minimum in (
            ("cv_folds", 2), ("permutation_repeats", 2), ("bootstrap_repeats", 100)
        ):
            value = getattr(self, name)
            if type(value) is not int or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")

    @classmethod
    def from_toml(cls, path: Path) -> "ExperimentConfig":
        """Load and validate the experiment table from a TOML file."""
        with path.open("rb") as file:
            document = tomllib.load(file)
        try:
            return cls(**document["experiment"])
        except (KeyError, TypeError) as error:
            raise ValueError(f"{path} must define a complete [experiment] table: {error}") from error
