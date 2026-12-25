"""Uncertainty for time-ordered data: day-block bootstrap and paired sign-flip tests."""

from itertools import product

import numpy as np

from shiftguard import config


def block_bootstrap_counts(
    n_days: int,
    reps: int = config.BOOTSTRAP_REPS,
    block: int = config.BOOTSTRAP_BLOCK_DAYS,
    seed: int = config.SEED,
) -> np.ndarray:
    """How often each day appears in each circular block-bootstrap resample (reps x n_days)."""
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n_days / block))
    starts = rng.integers(0, n_days, (reps, n_blocks))
    days = ((starts[:, :, None] + np.arange(block)) % n_days).reshape(reps, -1)[:, :n_days]
    counts = np.zeros((reps, n_days), dtype=int)
    np.add.at(counts, (np.arange(reps)[:, None], days), 1)
    return counts


def percentile_ci(samples: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(samples, [2.5, 97.5])
    return float(low), float(high)


def sign_flip_p_value(
    differences: np.ndarray, reps: int = config.SIGN_FLIP_REPS, seed: int = config.SEED
) -> float:
    """Two-sided paired sign-flip test of zero mean difference.

    Exact (all 2^n sign patterns) for n <= 12, otherwise Monte Carlo with the +1 correction.
    """
    d = np.asarray(differences, dtype=float)
    observed = abs(d.sum())
    tolerance = 1e-9 * max(1.0, np.abs(d).sum())
    if len(d) <= 12:
        signs = np.array(list(product([-1, 1], repeat=len(d))))
        return float(np.mean(np.abs(signs @ d) >= observed - tolerance))
    signs = np.random.default_rng(seed).choice([-1, 1], size=(reps, len(d)))
    return float((1 + np.sum(np.abs(signs @ d) >= observed - tolerance)) / (reps + 1))


def holm(p_values: np.ndarray) -> np.ndarray:
    """Holm step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.maximum.accumulate(p[order] * (len(p) - np.arange(len(p))))
    out = np.empty_like(p)
    out[order] = np.minimum(adjusted, 1.0)
    return out
