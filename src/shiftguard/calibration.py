"""Probability calibrators. Each maps a raw score in (0, 1) to a calibrated fraud probability."""

import warnings
from typing import NamedTuple

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from venn_abers import VennAbers


def _logit(score: np.ndarray) -> np.ndarray:
    clipped = np.clip(score, 1e-12, 1 - 1e-12)
    return np.log(clipped / (1 - clipped))


class PlattCalibrator:
    """Logistic regression on the model's log-odds (two parameters, effectively unpenalised)."""

    def fit(self, score: np.ndarray, y: np.ndarray) -> "PlattCalibrator":
        self.model_ = LogisticRegression(alpha=1e-6, max_iter=1000).fit(_logit(score)[:, None], y)
        return self

    def predict(self, score: np.ndarray) -> np.ndarray:
        return self.model_.predict_proba(_logit(score)[:, None])[:, 1]


class IsotonicCalibrator:
    """Monotone step function fitted by isotonic regression."""

    def fit(self, score: np.ndarray, y: np.ndarray) -> "IsotonicCalibrator":
        self.model_ = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(score, y)
        return self

    def predict(self, score: np.ndarray) -> np.ndarray:
        return self.model_.predict(score)


class VennAbersOutput(NamedTuple):
    """p0 <= p <= p1. The width p1 - p0 shows how little evidence backs the probability."""

    p: np.ndarray
    p0: np.ndarray
    p1: np.ndarray

    @property
    def width(self) -> np.ndarray:
        return self.p1 - self.p0


class VennAbersCalibrator:
    """Inductive Venn-Abers: two isotonic fits, one per hypothetical label of the new point."""

    def fit(self, score: np.ndarray, y: np.ndarray) -> "VennAbersCalibrator":
        self.model_ = VennAbers()
        with warnings.catch_warnings():
            # The library takes nanmin of an all-NaN slice at the last point and handles it.
            warnings.filterwarnings("ignore", "All-NaN slice", RuntimeWarning)
            self.model_.fit(_two_columns(score), np.asarray(y, dtype=float))
        return self

    @classmethod
    def from_arrays(cls, p0: np.ndarray, p1: np.ndarray, c: np.ndarray) -> "VennAbersCalibrator":
        """Rebuild a fitted calibrator from saved arrays, so serving needs no pickle files."""
        out = cls()
        out.model_ = VennAbers()
        out.model_.p0_, out.model_.p1_, out.model_.c_ = p0, p1, c
        return out

    def predict_interval(self, score: np.ndarray) -> VennAbersOutput:
        p, bounds = self.model_.predict_proba(_two_columns(score))
        return VennAbersOutput(p=p[:, 1], p0=bounds[:, 0], p1=bounds[:, 1])

    def predict(self, score: np.ndarray) -> np.ndarray:
        return self.predict_interval(score).p


def _two_columns(score: np.ndarray) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    return np.column_stack([1 - score, score])
