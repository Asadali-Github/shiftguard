"""Probability and ranking metrics. `weight` lets the bootstrap reuse the same code."""

import numpy as np

from shiftguard import config


def brier(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-row squared error (average it to get the Brier score)."""
    return (p - y) ** 2


def log_loss(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Per-row log loss, with probabilities clipped to [1e-6, 1 - 1e-6]."""
    q = np.clip(p, config.LOG_LOSS_CLIP, 1 - config.LOG_LOSS_CLIP)
    return -np.where(y == 1, np.log(q), np.log1p(-q))


class SortedEvaluator:
    """Sorts once, then evaluates ECE, PR-AUC and ROC-AUC for any row weights."""

    def __init__(self, y: np.ndarray, p: np.ndarray):
        self.order = np.argsort(p, kind="stable")
        self.y = np.asarray(y, dtype=float)[self.order]
        self.p = np.asarray(p, dtype=float)[self.order]
        # Last row of each group of tied scores, scanning from high to low score.
        self.ends = np.flatnonzero(np.r_[np.diff(self.p[::-1]) != 0, True])

    def _weights(self, weight: np.ndarray | None) -> np.ndarray:
        return np.ones(len(self.y)) if weight is None else np.asarray(weight, float)[self.order]

    def ece(self, weight: np.ndarray | None = None, bins: int = config.ECE_BINS) -> float:
        """Expected calibration error with equal-mass bins."""
        w = self._weights(weight)
        cumulative = np.cumsum(w)
        idx = np.minimum(((cumulative - w / 2) / cumulative[-1] * bins).astype(int), bins - 1)
        gap = np.bincount(idx, w * (self.p - self.y), minlength=bins)
        return float(np.abs(gap).sum() / cumulative[-1])

    def ranking(self, weight: np.ndarray | None = None) -> tuple[float, float]:
        """(PR-AUC as average precision, ROC-AUC), both tie-aware."""
        w = self._weights(weight)[::-1]
        y = self.y[::-1]
        tp = np.cumsum(w * y)[self.ends]
        seen = np.cumsum(w)[self.ends]
        fp = seen - tp
        precision = np.divide(tp, seen, out=np.zeros_like(tp), where=seen > 0)
        average_precision = np.sum(np.diff(np.r_[0, tp]) * precision) / tp[-1]
        area = np.sum(np.diff(np.r_[0, fp]) * (tp + np.r_[0, tp[:-1]]) / 2)
        return float(average_precision), float(area / (tp[-1] * fp[-1]))


def ece(y: np.ndarray, p: np.ndarray, bins: int = config.ECE_BINS) -> float:
    return SortedEvaluator(y, p).ece(bins=bins)


def summarise(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    evaluator = SortedEvaluator(y, p)
    pr_auc, roc_auc = evaluator.ranking()
    return {
        "brier": brier(y, p).mean(),
        "log_loss": log_loss(y, p).mean(),
        "ece_15bin": evaluator.ece(),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "mean_predicted": p.mean(),
        "observed_fraud_rate": y.mean(),
    }


def reliability_bins(y: np.ndarray, p: np.ndarray, bins: int = config.ECE_BINS) -> list[dict]:
    """Mean predicted probability against observed fraud rate in equal-mass bins."""
    order = np.argsort(p, kind="stable")
    return [
        {"bin": i, "n": len(ix), "mean_predicted": p[ix].mean(), "observed_rate": y[ix].mean()}
        for i, ix in enumerate(np.array_split(order, bins))
    ]
