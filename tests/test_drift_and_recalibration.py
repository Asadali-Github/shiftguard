import numpy as np
import pytest

from shiftguard import config, drift
from shiftguard.recalibration import adaptive_venn_abers, label_window

RNG = np.random.default_rng(0)
REFERENCE = RNG.normal(size=20_000)


def test_no_alarm_without_drift():
    result = drift.compare(REFERENCE, RNG.normal(size=10_000))
    assert result["psi"] < 0.01 and result["ks"] < 0.03 and result["wasserstein_std"] < 0.05


@pytest.mark.parametrize("shift", [0.5, 1.0])
def test_mean_shift_is_detected_and_sized(shift):
    result = drift.compare(REFERENCE, RNG.normal(shift, 1, 10_000))
    assert result["psi"] > drift.PSI_ALERT
    assert result["wasserstein_std"] == pytest.approx(shift, abs=0.05)
    assert result["ks"] > 0.15


def test_new_missing_values_count_as_drift():
    current = RNG.normal(size=10_000)
    current[:4_000] = np.nan
    result = drift.compare(REFERENCE, current)
    assert result["psi"] > drift.PSI_ALERT
    assert result["missing_rate_change"] == pytest.approx(0.4)


def test_constant_and_empty_columns_do_not_crash():
    assert drift.psi(np.ones(100), np.ones(50)) == pytest.approx(0, abs=1e-6)
    assert drift.psi(np.full(100, np.nan), np.full(50, np.nan)) == pytest.approx(0, abs=1e-6)


def test_label_window_respects_the_delay():
    dt = np.arange(0, 60) * config.DAY
    usable = label_window(dt, 50 * config.DAY, delay_days=14, lookback_seconds=20 * config.DAY)
    np.testing.assert_array_equal(np.flatnonzero(usable), np.arange(16, 36))


def _adaptive(y):
    dt = np.arange(8_000) * (80 * config.DAY / 8_000)
    score = np.random.default_rng(3).beta(1, 4, 8_000)
    test_start = 60 * config.DAY
    is_test = dt >= test_start
    week = ((dt[is_test] - test_start) // config.WEEK).astype(int)
    out, _ = adaptive_venn_abers(
        score, y, dt, is_test, week, test_start, delay_days=14, lookback_seconds=30 * config.DAY
    )
    return out.p, dt, week


def test_recalibration_never_uses_labels_that_have_not_arrived():
    """Flipping every label that is still unknown must leave the predictions unchanged."""
    y = (np.random.default_rng(4).random(8_000) < 0.2).astype(int)
    base, dt, week = _adaptive(y)
    for w in np.unique(week):
        unknown = dt >= 60 * config.DAY + w * config.WEEK - 14 * config.DAY
        changed, _, _ = _adaptive(np.where(unknown, 1 - y, y))
        np.testing.assert_array_equal(base[week == w], changed[week == w])


def test_recalibration_follows_a_change_in_fraud_rate():
    rng = np.random.default_rng(5)
    dt_days = np.arange(8_000) / 100
    y = (rng.random(8_000) < np.where(dt_days < 45, 0.05, 0.30)).astype(int)
    p, _, week = _adaptive(y)
    assert p[week == week.max()].mean() > 2 * p[week == 0].mean()
