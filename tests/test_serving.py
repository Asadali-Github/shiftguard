"""The served model must reproduce the offline pipeline."""

import numpy as np
import pytest

from scripts import run_experiment
from shiftguard import config, policy
from shiftguard.data import load_mart
from shiftguard.serving import ServingBundle, online_review_cutoff


@pytest.fixture(scope="module")
def served(ci_db, tmp_path_factory):
    folder = tmp_path_factory.mktemp("bundle")
    out = tmp_path_factory.mktemp("out")
    run_experiment.run(ci_db, out, folder, config.DEMO_LGBM_PARAMS)
    return ServingBundle.load(folder), load_mart(ci_db)


def test_served_scores_match_offline_scores(served):
    bundle, frame = served
    _, _, offline, _ = run_experiment.fit_and_score(frame, config.DEMO_LGBM_PARAMS)
    test = (frame["split"] == "test").to_numpy()
    rows = frame.loc[test, bundle.features].astype(object)
    payload = rows.where(rows.notna(), None).to_dict("records")
    results = bundle.score(payload, frame.loc[test, "amount"].to_numpy(), 0.05, batch=True)
    np.testing.assert_allclose([r["raw_score"] for r in results], offline[test], rtol=1e-9)


def test_online_cutoff_matches_the_budget_on_the_weeks_it_was_tuned_on():
    rng = np.random.default_rng(0)
    p, amount = rng.beta(0.3, 6, 8_000), rng.lognormal(4, 1, 8_000)
    week = np.repeat(range(4), 2_000)
    cutoff = online_review_cutoff(p, amount, week, 0.05, 1.0)
    share = np.mean(policy.value_of_review(p, amount) > cutoff)
    assert share == pytest.approx(0.05, abs=0.005)
