"""Configuration for the fixed credit scoring benchmark protocol."""

from dataclasses import dataclass, fields
import math
from pathlib import Path
import tomllib


def _is_integer(value: object) -> bool:
    # bool is a subclass of int; a TOML `true` must not pass as a number.
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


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
        if not _is_integer(self.seed) or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        for name in ("validation_fraction", "test_fraction", "threshold_beta"):
            value = getattr(self, name)
            if not _is_real(value) or not math.isfinite(value):
                raise ValueError(f"{name} must be a finite number, not {value!r}")
        if not (
            0 < self.validation_fraction < 1
            and 0 < self.test_fraction < 1
            and self.validation_fraction + self.test_fraction < 1
        ):
            raise ValueError("validation and test fractions must leave a nonempty training split")
        if not self.threshold_beta > 0:
            raise ValueError("threshold_beta must be finite and positive")
        for name, minimum in (
            ("cv_folds", 2), ("permutation_repeats", 2), ("bootstrap_repeats", 100)
        ):
            value = getattr(self, name)
            if not _is_integer(value) or value < minimum:
                raise ValueError(f"{name} must be an integer of at least {minimum}")

    @classmethod
    def from_toml(cls, path: Path) -> "ExperimentConfig":
        """Load and validate the [experiment] table from a TOML file."""
        with path.open("rb") as file:
            document = tomllib.load(file)
        table = document.get("experiment")
        if not isinstance(table, dict):
            raise ValueError(f"{path} must define an [experiment] table")
        expected = {field.name for field in fields(cls)}
        missing, unknown = sorted(expected - set(table)), sorted(set(table) - expected)
        if missing or unknown:
            raise ValueError(f"{path} [experiment] table: missing keys {missing}, unknown keys {unknown}")
        return cls(**table)
