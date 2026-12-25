"""End-to-end run on the synthetic fixture, plus checks on what each stage may see."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts import run_experiment
from shiftguard import config
from shiftguard.data import METADATA, CategoryEncoder, feature_columns, load_mart

FAST = {"num_leaves": 7, "min_data_in_leaf": 20, "num_threads": 2}


@pytest.fixture(scope="module")
def frame(ci_db):
    return load_mart(ci_db)


@pytest.fixture(scope="module")
def results(ci_db, tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    return run_experiment.run(ci_db, out, None, FAST), out


def test_metadata_never_reaches_the_model(frame):
    columns = feature_columns(frame)
    assert not set(columns) & {*METADATA, "amount"}
    assert not [c for c in columns if "fraud" in c]


def test_later_splits_cannot_influence_model_or_encoder(frame):
    """Scramble every row after Train: the model must give identical scores to the same inputs."""
    model, encoder, _, _ = run_experiment.fit_and_score(frame, FAST)
    scrambled = frame.copy()
    later = scrambled["split"] != "train"
    scrambled.loc[later, "is_fraud"] = 1 - scrambled.loc[later, "is_fraud"]
    scrambled.loc[later, "v1"] = 99.0
    scrambled.loc[later, "card4"] = "never seen"
    other_model, other_encoder, _, _ = run_experiment.fit_and_score(scrambled, FAST)
    assert encoder.levels == other_encoder.levels
    assert model.model_to_string() == other_model.model_to_string()


def test_encoder_handles_rare_unseen_and_missing_levels():
    train = pd.DataFrame({"c": ["a"] * 5 + ["b"] * 5 + ["rare"]})
    encoder = CategoryEncoder(min_count=5).fit(train, ["c"])
    new = pd.DataFrame({"c": ["a", "b", "rare", "unseen", None]})
    codes = encoder.transform(new, ["c"])["c"].to_numpy()
    np.testing.assert_array_equal(codes, [0, 1, 2, np.nan, np.nan])


def test_outputs_are_complete_and_labelled_synthetic(results):
    tables, out = results
    assert json.loads((out / "run_info.json").read_text())["synthetic_data"] is True
    assert "SYNTHETIC DATA" in (out / "summary_report.md").read_text(encoding="utf-8")
    for name in tables:
        assert (out / f"{name}.csv").stat().st_size > 0
    assert len(list(out.glob("*.png"))) == 7


def test_review_budget_holds_in_every_reported_window(results):
    weekly = results[0]["decision_policy_by_window"]
    reviews = (weekly["escalate_rate"] * weekly["n"]).round()
    assert (reviews <= np.floor(weekly["budget"] * weekly["n"] + 1e-9)).all()


def test_costs_add_up(results):
    tables, _ = results
    total = tables["decision_policy_comparison"].set_index(["budget", "strategy"])
    parts = total[["missed_fraud_loss", "false_block_cost", "review_cost"]].sum(axis=1)
    np.testing.assert_allclose(parts, total["total_cost"])
    weekly = tables["decision_policy_by_window"].groupby(["budget", "strategy"])["total_cost"].sum()
    np.testing.assert_allclose(weekly.reindex(total.index), total["total_cost"])


def test_policy_tuning_picks_the_lowest_validation_cost(results):
    tuning = results[0]["policy_tuning_validation"]
    for _, trials in tuning.groupby(["budget", "strategy"]):
        chosen = trials[trials["selected"]]
        assert len(chosen) == 1
        assert chosen["validation_cost"].item() == trials["validation_cost"].min()


def test_synthetic_runs_cannot_overwrite_real_results(ci_db):
    with pytest.raises(SystemExit, match="Refusing"):
        run_experiment.run(ci_db, run_experiment.ROOT / "results", None, FAST)
    assert config.REAL_ROW_COUNT == 590_540
