import numpy as np
import pytest
from mapie.classification import SplitConformalClassifier
from sklearn.base import BaseEstimator, ClassifierMixin

from shiftguard.conformal import ConformalClassifier, coverage_summary


def _exchangeable(seed, n):
    rng = np.random.default_rng(seed)
    p = rng.beta(0.5, 5, n)
    return p, (rng.random(n) < p).astype(int)


class _PassThrough(ClassifierMixin, BaseEstimator):
    """A 'fitted' classifier whose single feature already is the fraud probability."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = 1
        return self

    def predict_proba(self, X):
        return np.column_stack([1 - X[:, 0], X[:, 0]])

    def predict(self, X):
        return (X[:, 0] > 0.5).astype(int)


@pytest.mark.parametrize("alpha", [0.05, 0.10, 0.20])
@pytest.mark.parametrize("mondrian", [False, True])
def test_coverage_holds_on_exchangeable_data(alpha, mondrian):
    """Average over repeats, because the guarantee is about the average calibration draw."""
    results = []
    for seed in range(30):
        c = ConformalClassifier(alpha, mondrian).fit(*_exchangeable(seed, 4_000))
        p, y = _exchangeable(1_000 + seed, 4_000)
        results.append(coverage_summary(c.predict_set(p), y))
    keys = ["coverage_legit", "coverage_fraud"] if mondrian else ["coverage"]
    for key in keys:
        mean = np.mean([r[key] for r in results])
        assert 1 - alpha - 0.01 <= mean <= 1 - alpha + 0.02


def test_split_conformal_can_undercover_the_rare_class():
    p, y = _exchangeable(0, 20_000)
    split = coverage_summary(ConformalClassifier(0.1, False).fit(p, y).predict_set(p), y)
    mondrian = coverage_summary(ConformalClassifier(0.1, True).fit(p, y).predict_set(p), y)
    assert split["coverage_fraud"] < 0.7
    assert mondrian["coverage_fraud"] > 0.89


@pytest.mark.parametrize("alpha", [0.02, 0.10])
def test_split_sets_match_mapie(alpha):
    p_cal, y_cal = _exchangeable(1, 2_000)
    p_new, _ = _exchangeable(2, 2_000)
    estimator = _PassThrough().fit(None, None)
    reference = SplitConformalClassifier(estimator, confidence_level=1 - alpha, prefit=True)
    reference.conformalize(p_cal[:, None], y_cal)
    expected = reference.predict_set(p_new[:, None])[1][:, :, 0]
    ours = ConformalClassifier(alpha, mondrian=False).fit(p_cal, y_cal).predict_set(p_new)
    np.testing.assert_array_equal(ours, expected)


def test_too_few_calibration_rows_give_the_full_set():
    c = ConformalClassifier(0.1, mondrian=True).fit(np.full(5, 0.3), np.array([0, 0, 0, 1, 1]))
    assert c.predict_set(np.array([0.01, 0.99])).all()
