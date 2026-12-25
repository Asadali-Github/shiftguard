"""Weekly recalibration that only uses labels old enough to have arrived."""

import numpy as np

from shiftguard import config
from shiftguard.calibration import VennAbersCalibrator, VennAbersOutput


def label_window(
    transaction_dt: np.ndarray, week_start: float, delay_days: int, lookback_seconds: float
) -> np.ndarray:
    """Rows whose label is known at `week_start`, limited to a trailing look-back."""
    newest = week_start - delay_days * config.DAY
    return (transaction_dt < newest) & (transaction_dt >= newest - lookback_seconds)


def adaptive_venn_abers(
    score: np.ndarray,
    y: np.ndarray,
    transaction_dt: np.ndarray,
    test_mask: np.ndarray,
    test_week: np.ndarray,
    test_start: float,
    delay_days: int,
    lookback_seconds: float,
) -> tuple[VennAbersOutput, list[int]]:
    """Refit Venn-Abers at the start of each test week on delayed labels; score that week."""
    out = {name: np.empty(int(test_mask.sum())) for name in ("p", "p0", "p1")}
    sizes = []
    test_score = score[test_mask]
    for week in np.unique(test_week):
        start = test_start + week * config.WEEK
        usable = label_window(transaction_dt, start, delay_days, lookback_seconds)
        fitted = VennAbersCalibrator().fit(score[usable], y[usable])
        rows = test_week == week
        result = fitted.predict_interval(test_score[rows])
        for name, values in out.items():
            values[rows] = getattr(result, name)
        sizes.append(int(usable.sum()))
    return VennAbersOutput(**out), sizes
