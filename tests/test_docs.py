"""Docs must quote the result CSVs exactly, and their links and images must exist."""

import json
import re

import pandas as pd
import pytest

from scripts.sync_docs import DOCS, ROOT, money, read, sync


def prose(path) -> str:
    """The document without its generated tables, so a table cannot satisfy a check on the text."""
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"<!-- BEGIN:(\w+) -->.*?<!-- END:\1 -->", "", text, flags=re.DOTALL)
    return re.sub(r"\s+", " ", text)


README, CARD = map(prose, DOCS)


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_tables_match_the_csvs(path):
    text = path.read_text(encoding="utf-8")
    assert "<!-- BEGIN:" in text
    assert sync(text) == text, "Run: uv run python scripts/sync_docs.py"


@pytest.fixture(scope="module")
def facts():
    policy = read("decision_policy_comparison").set_index(["strategy", "budget"])
    frontier = read("budget_frontier").set_index(["strategy", "budget"])["total_cost"]
    tests = read("paired_tests")
    cost = tests[(tests["metric"] == "cost") & (tests["strategy_a"] == "venn_abers_vor")]
    cost = cost.set_index(["strategy_b", "budget"])
    coverage = read("conformal_coverage")
    coverage = coverage[(coverage["window"] == "test_all") & (coverage["alpha"] == 0.1)]
    return {
        "policy": policy,
        "frontier": frontier,
        "tests": cost,
        "coverage": coverage.set_index("variant"),
        "drift": read("drift_monitoring_windows").set_index("window"),
        "splits": read("split_summary").set_index("split"),
        "info": json.loads((ROOT / "results/run_info.json").read_text()),
    }


def test_readme_headline_numbers(facts):
    primary = facts["tests"].loc[("raw_vor", 0.05)]
    review = facts["tests"].loc[("raw_threshold_tuned", 0.05)]
    ours = facts["policy"].loc[("venn_abers_vor", 0.05)]
    cutoff = facts["frontier"][("raw_threshold_tuned", 0.05)]
    no_reviews = facts["frontier"][("venn_abers_vor", 0.0)]
    split, mondrian = facts["coverage"].loc["split"], facts["coverage"].loc["mondrian"]
    expected = [
        f"**{money(review['difference_b_minus_a'])} less**",
        f"{money(review['ci_low'])} to {money(review['ci_high'])}",
        f"{money(cutoff - no_reviews)} came from letting the blocking rule",
        f"{money(no_reviews - ours['total_cost'])} from the reviews",
        f"**{ours['savings_pct_of_fraud_loss']:.1f}%** of the loss",
        f"**{money(primary['difference_b_minus_a'])}** difference",
        (
            f"{money(primary['ci_low'])} to {money(primary['ci_high'])}, "
            f"p = {primary['p_daily_sign_flip']:.4f}"
        ),
        f"covered {split['coverage']:.1%} of all transactions",
        f"**{split['coverage_fraud']:.1%}** of fraud",
        f"covered {mondrian['coverage_fraud']:.1%} of fraud",
        f"costs {money(facts['policy'].loc[('approve_all', 0.05), 'total_cost'])}",
        f"{facts['info']['n_rows']:,} real card transactions",
    ]
    for text in expected:
        assert text in README, text


def test_model_card_numbers(facts):
    two = facts["tests"].loc[("raw_vor", 0.02)]
    drift, test_weeks = facts["drift"], facts["drift"].filter(like="test_w", axis=0)
    expected = [
        f"{facts['info']['n_features']} features, {facts['info']['best_iteration']} trees",
        f"single cut-off ({money(facts['frontier'][('raw_threshold_tuned', 0.05)])})",
        f"no reviews: {money(facts['frontier'][('venn_abers_vor', 0.0)])}",
        f"5% of cases: {money(facts['frontier'][('venn_abers_vor', 0.05)])}",
        f"it was {money(two['difference_b_minus_a'])} cheaper",
        f"({money(two['ci_low'])} to {money(two['ci_high'])})",
        f"score PSI {test_weeks['score_psi'].max():.4f}",
        (
            f"fraud fell to {drift.loc['test_w0', 'fraud_rate']:.2%} after "
            f"{facts['splits'].loc['calibration', 'fraud_rate']:.2%}"
        ),
        f"fraud rose to {drift.loc['test_w3', 'fraud_rate']:.2%}",
    ]
    for text in expected:
        assert text in CARD, text
    assert test_weeks["ece_venn_abers"].idxmax() == "test_w0"
    assert test_weeks["ece_raw"].idxmax() == "test_w3"
    assert (drift["n_features_psi_above_0.2"] == 2).all()
    assert drift["venn_abers_mean_width"].round(4).eq(0.0008).all()


def test_statements_about_recalibration():
    tests = read("paired_tests")
    refit = tests[tests["family"] == "recalibration"]
    clear = (refit["ci_low"] > 0) | (refit["ci_high"] < 0)
    assert refit.loc[clear, ["metric", "strategy_a"]].to_numpy().tolist() == [
        ["ece_15bin", "adaptive_delay_14d"]
    ]
    weekly = read("adaptive_recalibration")
    weekly = weekly[(weekly["arm"] == "adaptive_delay_14d") & (weekly["window"] != "test_all")]
    assert (weekly["ece_15bin_lift"] < 0).sum() == 2


def test_no_calibrator_clearly_beats_raw_scores():
    tests = read("paired_tests")
    rows = tests[(tests["family"] == "calibration") & (tests["strategy_b"] == "raw")]
    assert ((rows["ci_low"] < 0) & (rows["ci_high"] > 0)).all()


@pytest.mark.parametrize("path", [*DOCS, ROOT / "bi/POWERBI_DASHBOARD_SPEC.md"], ids=str)
def test_relative_links_and_images_exist(path):
    targets = re.findall(r"\]\((?!https?://|#)([^)#]+)", path.read_text(encoding="utf-8"))
    assert targets
    for target in targets:
        assert (path.parent / target).exists(), target


def test_committed_results_come_from_the_real_data(facts):
    assert facts["info"]["synthetic_data"] is False
    assert pd.Series(facts["splits"]["n_rows"]).sum() == 590_540
