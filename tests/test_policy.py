import numpy as np
import pytest

from shiftguard import policy
from shiftguard.policy import APPROVE, BLOCK, ESCALATE


def _book(seed=0, n=5_000):
    rng = np.random.default_rng(seed)
    p = rng.beta(0.3, 6, n)
    amount = np.round(rng.lognormal(4, 1, n), 2)
    return p, (rng.random(n) < p).astype(int), amount, np.sort(rng.integers(0, 4, n))


@pytest.mark.parametrize("budget", [0.0, 0.02, 0.05, 0.10, 0.20, 1.0])
@pytest.mark.parametrize("uncertain_first", [False, True])
def test_weekly_review_budget_is_never_exceeded(budget, uncertain_first):
    p, _, amount, week = _book()
    mask = p > 0.02 if uncertain_first else None
    actions = policy.decide(p, amount, week, budget, uncertain=mask)
    for w in range(4):
        in_week = week == w
        assert (actions[in_week] == ESCALATE).sum() <= np.floor(budget * in_week.sum() + 1e-9)


def test_only_reviews_with_positive_value_are_escalated():
    p, _, amount, week = _book()
    actions = policy.decide(p, amount, week, budget=1.0)
    automatic = np.minimum(p * amount, (1 - p) * policy.false_positive_cost(amount))
    np.testing.assert_array_equal(actions == ESCALATE, automatic > 8.0)


def test_escalated_rows_have_the_highest_value_of_review():
    p, _, amount, week = _book()
    actions = policy.decide(p, amount, week, budget=0.02)
    value = np.minimum(p * amount, (1 - p) * policy.false_positive_cost(amount))
    for w in range(4):
        chosen = (week == w) & (actions == ESCALATE)
        assert value[chosen].min() >= value[(week == w) & ~chosen].max()


def test_automatic_action_is_the_cheaper_expected_loss():
    p, _, amount, week = _book()
    actions = policy.decide(p, amount, week, budget=0.0)
    cheaper_to_block = (1 - p) * policy.false_positive_cost(amount) < p * amount
    np.testing.assert_array_equal(actions == BLOCK, cheaper_to_block)


def test_uncertain_rows_go_first_when_requested():
    p, amount = np.full(100, 0.1), np.full(100, 200.0)
    mask = np.arange(100) >= 95
    actions = policy.decide(p, amount, np.zeros(100), 0.05, uncertain=mask)
    np.testing.assert_array_equal(np.flatnonzero(actions == ESCALATE), np.arange(95, 100))


def test_realised_cost_matches_the_cost_matrix():
    actions = np.array([APPROVE, APPROVE, BLOCK, BLOCK, ESCALATE, ESCALATE])
    y = np.array([1, 0, 1, 0, 1, 0])
    cost = policy.realised_cost(actions, y, np.full(6, 100.0))
    np.testing.assert_allclose(cost, [100, 0, 0, 17, 8, 8])


def test_tuning_picks_the_cheapest_trial_and_prefers_theory_on_ties():
    p, y, amount, week = _book()
    params, trials = policy.tune_policy(p, y, amount, week, 0.05)
    costs = {t["block_multiplier"]: t["cost"] for t in trials}
    assert costs[params.block_multiplier] == min(costs.values())
    no_fraud, _ = policy.tune_policy(p * 0, y, amount, week, 0.05)
    assert no_fraud.block_multiplier == 1.0
