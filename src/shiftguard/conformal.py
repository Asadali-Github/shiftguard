"""Split and Mondrian (class-conditional) conformal prediction sets for binary labels.

Nonconformity is 1 - p(label). MAPIE 1.x has no class-conditional mode, so both variants are
implemented here; tests check the split variant against MAPIE.
"""

import numpy as np


def _conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """The ceil((n + 1)(1 - alpha))-th smallest score, or infinity if n is too small."""
    n = len(scores)
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    return float(np.sort(scores)[rank - 1]) if rank <= n else float("inf")


class ConformalClassifier:
    """`predict_set` returns two boolean columns: label 0 in the set, label 1 in the set."""

    def __init__(self, alpha: float, mondrian: bool):
        self.alpha = alpha
        self.mondrian = mondrian

    def fit(self, p_fraud: np.ndarray, y: np.ndarray) -> "ConformalClassifier":
        nonconformity = np.where(y == 1, 1 - p_fraud, p_fraud)
        if self.mondrian:
            q = [_conformal_quantile(nonconformity[y == label], self.alpha) for label in (0, 1)]
        else:
            q = [_conformal_quantile(nonconformity, self.alpha)] * 2
        self.quantiles_ = np.array(q)
        return self

    def predict_set(self, p_fraud: np.ndarray) -> np.ndarray:
        return np.column_stack([p_fraud <= self.quantiles_[0], 1 - p_fraud <= self.quantiles_[1]])


def coverage_summary(sets: np.ndarray, y: np.ndarray) -> dict[str, float]:
    covered = np.where(y == 1, sets[:, 1], sets[:, 0])
    size = sets.sum(axis=1)
    return {
        "coverage": covered.mean(),
        "coverage_legit": covered[y == 0].mean(),
        "coverage_fraud": covered[y == 1].mean(),
        "ambiguous_rate": (size == 2).mean(),
        "empty_rate": (size == 0).mean(),
        "mean_set_size": size.mean(),
    }
