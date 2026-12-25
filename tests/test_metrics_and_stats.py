import numpy as np
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.metrics import log_loss as sk_log_loss

from shiftguard import metrics, stats


@pytest.fixture
def scored():
    rng = np.random.default_rng(0)
    p = np.round(rng.beta(0.5, 5, 4_000), 3)  # rounding creates ties
    return (rng.random(4_000) < p).astype(int), p


def test_metrics_match_scikit_learn(scored):
    y, p = scored
    out = metrics.summarise(y, p)
    assert out["brier"] == pytest.approx(brier_score_loss(y, p))
    assert out["log_loss"] == pytest.approx(sk_log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)))
    assert out["pr_auc"] == pytest.approx(average_precision_score(y, p))
    assert out["roc_auc"] == pytest.approx(roc_auc_score(y, p))


def test_weighted_metrics_equal_repeated_rows(scored):
    """The bootstrap uses integer weights instead of physically repeating rows."""
    y, p = scored
    weight = np.random.default_rng(1).integers(0, 4, len(y))
    ranked = metrics.SortedEvaluator(y, p).ranking(weight)
    repeated = metrics.SortedEvaluator(np.repeat(y, weight), np.repeat(p, weight)).ranking()
    assert ranked == pytest.approx(repeated)


def test_ece_known_values():
    y = np.tile([0, 0, 0, 1], 1_500)
    assert metrics.ece(y, np.full(len(y), 0.25)) == pytest.approx(0, abs=0.002)
    assert metrics.ece(y, np.full(len(y), 0.60)) == pytest.approx(0.35, abs=0.002)


def test_block_bootstrap_keeps_length_and_neighbouring_days():
    counts = stats.block_bootstrap_counts(28, reps=500, block=3)
    assert counts.shape == (500, 28)
    assert (counts.sum(axis=1) == 28).all()
    neighbours = np.mean([np.corrcoef(c, np.roll(c, 1))[0, 1] for c in counts])
    assert neighbours > 0.3


def test_sign_flip_exact_values():
    assert stats.sign_flip_p_value(np.array([1.0, 2.0, 3.0, 4.0])) == pytest.approx(2 / 16)
    assert stats.sign_flip_p_value(np.array([1.0, -1.0])) == 1.0
    assert stats.sign_flip_p_value(np.zeros(4)) == 1.0


def test_sign_flip_detects_effects_and_controls_false_positives():
    rng = np.random.default_rng(2)
    assert stats.sign_flip_p_value(rng.normal(2, 1, 28), reps=5_000) < 0.001
    null = [stats.sign_flip_p_value(rng.normal(0, 1, 28), reps=500, seed=i) for i in range(400)]
    assert np.mean(np.array(null) < 0.05) < 0.085


def test_holm_adjustment():
    np.testing.assert_allclose(stats.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
