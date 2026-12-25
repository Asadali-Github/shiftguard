"""Drift detectors comparing a current window with a fixed reference sample."""

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance

PSI_ALERT = 0.2  # common industry rule of thumb: > 0.2 is a major shift


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population Stability Index on reference deciles, with missing values as their own bin."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    present = reference[~np.isnan(reference)]
    cuts = np.linspace(0, 1, bins + 1)[1:-1]
    edges = np.unique(np.quantile(present, cuts)) if len(present) else np.array([])

    def shares(x: np.ndarray) -> np.ndarray:
        missing = np.isnan(x)
        counts = np.bincount(np.searchsorted(edges, x[~missing]), minlength=len(edges) + 1)
        return np.maximum(np.r_[counts, missing.sum()] / len(x), 1e-6)

    expected, actual = shares(reference), shares(current)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def compare(reference: np.ndarray, current: np.ndarray) -> dict[str, float]:
    """PSI, KS statistic and Wasserstein distance (in reference standard deviations)."""
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    ref, cur = reference[~np.isnan(reference)], current[~np.isnan(current)]
    out = {"psi": psi(reference, current), "ks": np.nan, "wasserstein_std": np.nan}
    if len(ref) and len(cur):
        out["ks"] = float(ks_2samp(ref, cur, method="asymp").statistic)
        scale = ref.std()
        out["wasserstein_std"] = float(wasserstein_distance(ref, cur) / scale) if scale else 0.0
    out["missing_rate_change"] = float(np.isnan(current).mean() - np.isnan(reference).mean())
    return out


def feature_drift(
    reference: pd.DataFrame, current: pd.DataFrame, features: list[str]
) -> pd.DataFrame:
    rows = [{"feature": f} | compare(reference[f], current[f]) for f in features]
    return pd.DataFrame(rows)
