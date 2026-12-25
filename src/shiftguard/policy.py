"""Cost-sensitive APPROVE / BLOCK / ESCALATE policy with a hard weekly review budget."""

from dataclasses import dataclass
from itertools import product

import numpy as np

from shiftguard import config

APPROVE, BLOCK, ESCALATE = 0, 1, 2


@dataclass(frozen=True)
class PolicyParams:
    """block_multiplier scales the break-even threshold p*; 1.0 is the theoretical optimum.

    priority_alpha, if set, escalates "uncertain" rows first (see `uncertain_mask`).
    """

    block_multiplier: float = 1.0
    priority_alpha: float | None = None


def false_positive_cost(amount: np.ndarray) -> np.ndarray:
    return config.FP_FIXED_COST + config.FP_AMOUNT_RATE * amount


def break_even_probability(amount: np.ndarray) -> np.ndarray:
    """Block when p exceeds this value: C_fp / (C_fp + amount)."""
    cost = false_positive_cost(amount)
    return cost / (cost + amount)


def value_of_review(p: np.ndarray, amount: np.ndarray, block_multiplier: float = 1.0) -> np.ndarray:
    """Expected money saved by a review instead of the automatic action (can be negative)."""
    block = p > block_multiplier * break_even_probability(amount)
    expected_loss = np.where(block, (1 - p) * false_positive_cost(amount), p * amount)
    return expected_loss - config.REVIEW_COST


def decide(
    p: np.ndarray,
    amount: np.ndarray,
    window: np.ndarray,
    budget: float,
    block_multiplier: float = 1.0,
    uncertain: np.ndarray | None = None,
) -> np.ndarray:
    """Choose one action per row, escalating at most floor(budget * n) rows in each window."""
    block = p > block_multiplier * break_even_probability(amount)
    value = value_of_review(p, amount, block_multiplier)
    first = np.zeros(len(p), dtype=bool) if uncertain is None else uncertain

    actions = np.where(block, BLOCK, APPROVE)
    for w in np.unique(window):
        rows = np.flatnonzero(window == w)
        capacity = int(np.floor(budget * len(rows) + 1e-9))
        worthwhile = rows[value[rows] > 0]
        order = np.lexsort((-value[worthwhile], ~first[worthwhile]))
        actions[worthwhile[order[:capacity]]] = ESCALATE
    return actions


def realised_cost(actions: np.ndarray, y: np.ndarray, amount: np.ndarray) -> np.ndarray:
    """Actual cost per row once the true label is known. Reviews are assumed to be correct."""
    return np.select(
        [actions == ESCALATE, actions == BLOCK],
        [np.full(len(y), config.REVIEW_COST), (1 - y) * false_positive_cost(amount)],
        default=y * amount,
    )


def uncertain_mask(
    p0: np.ndarray, p1: np.ndarray, conformal_sets: np.ndarray, amount: np.ndarray
) -> np.ndarray:
    """Venn-Abers interval straddles the break-even point, or the conformal set is {0, 1}."""
    threshold = break_even_probability(amount)
    return ((p0 <= threshold) & (threshold < p1)) | conformal_sets.all(axis=1)


def tune_policy(
    p: np.ndarray,
    y: np.ndarray,
    amount: np.ndarray,
    window: np.ndarray,
    budget: float,
    uncertain_by_alpha: dict[float, np.ndarray] | None = None,
) -> tuple[PolicyParams, list[dict]]:
    """Grid-search the policy parameters. Call this with OOT Validation rows only."""
    trials = []
    for multiplier, alpha in product(config.BLOCK_MULTIPLIERS, uncertain_by_alpha or [None]):
        mask = uncertain_by_alpha[alpha] if uncertain_by_alpha else None
        actions = decide(p, amount, window, budget, multiplier, mask)
        cost = realised_cost(actions, y, amount).sum()
        trials.append({"block_multiplier": multiplier, "priority_alpha": alpha, "cost": cost})
    best = min(trials, key=lambda t: t["cost"])
    return PolicyParams(best["block_multiplier"], best["priority_alpha"]), trials


def tune_score_threshold(p: np.ndarray, y: np.ndarray, amount: np.ndarray) -> float:
    """Best single block threshold with no reviews (a simple, strong baseline)."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    fp_cost = (1 - y) * false_positive_cost(amount)
    costs = [np.where(p > t, fp_cost, y * amount).sum() for t in grid]
    return float(grid[int(np.argmin(costs))])
