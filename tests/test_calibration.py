import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from shiftguard import metrics
from shiftguard.calibration import IsotonicCalibrator, PlattCalibrator, VennAbersCalibrator


def _sample(seed, n):
    """Scores that are systematically too high: the true probability is 0.4 * score."""
    rng = np.random.default_rng(seed)
    score = rng.beta(0.6, 4, n)
    return score, (rng.random(n) < 0.4 * score).astype(int)


@pytest.mark.parametrize("seed", range(5))
def test_venn_abers_bounds_are_ordered(seed):
    score, y = _sample(seed, 600)
    grid = np.r_[0.0, 1.0, np.random.default_rng(seed).random(500), score]
    out = VennAbersCalibrator().fit(score, y).predict_interval(grid)
    assert (out.p0 >= 0).all() and (out.p1 <= 1).all()
    assert (out.p0 <= out.p + 1e-12).all() and (out.p <= out.p1 + 1e-12).all()
    np.testing.assert_allclose(out.p, out.p1 / (1 - out.p0 + out.p1))
    np.testing.assert_allclose(out.width, out.p1 - out.p0)


def test_venn_abers_matches_brute_force_isotonic_regression():
    """p0 and p1 are, by definition, isotonic fits with the new point added as 0 and as 1."""
    score, y = _sample(1, 120)
    score = np.round(score, 2)  # create ties
    grid = np.linspace(0, 1, 23)
    out = VennAbersCalibrator().fit(score, y).predict_interval(grid)
    for x, p0, p1 in zip(grid, out.p0, out.p1, strict=True):
        for label, got in ((0, p0), (1, p1)):
            fit = IsotonicRegression().fit(np.r_[score, x], np.r_[y, label])
            assert got == pytest.approx(fit.predict([x])[0], abs=1e-9)


def test_venn_abers_interval_narrows_with_more_data():
    """Checked on scores up to 0.3, where most of the sample lies."""
    widths = [
        VennAbersCalibrator().fit(*_sample(3, n)).predict_interval(np.linspace(0, 0.3, 50)).width
        for n in (200, 20_000)
    ]
    assert widths[1].mean() < widths[0].mean() / 3


@pytest.mark.parametrize("calibrator", [PlattCalibrator, IsotonicCalibrator, VennAbersCalibrator])
def test_calibrators_fix_a_known_distortion(calibrator):
    fitted = calibrator().fit(*_sample(10, 20_000))
    score, y = _sample(11, 20_000)
    p = fitted.predict(score)
    assert metrics.ece(y, p) < 0.25 * metrics.ece(y, score)
    assert (np.diff(fitted.predict(np.linspace(0.001, 0.999, 200))) >= -1e-12).all()
