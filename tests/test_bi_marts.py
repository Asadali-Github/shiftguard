"""The committed BI marts must agree with results/*.csv and with the dashboard spec."""

import re

import numpy as np
import pandas as pd
import pytest

from scripts.export_bi_marts import MAX_BYTES, ROOT, build_marts

RESULTS = ROOT / "results"
MARTS = RESULTS / "bi_marts"
PROJECT = ROOT / "bi" / "ShiftGuard.SemanticModel" / "definition"
SPEC = (ROOT / "bi" / "POWERBI_DASHBOARD_SPEC.md").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def marts():
    return {path.stem: pd.read_csv(path) for path in MARTS.glob("*.csv")}


def test_committed_marts_match_a_fresh_export(marts):
    fresh = build_marts(RESULTS)
    assert set(fresh) == set(marts)
    for name, table in fresh.items():
        pd.testing.assert_frame_equal(
            table.reset_index(drop=True), marts[name], check_dtype=False, rtol=1e-9
        )
    assert sum(p.stat().st_size for p in MARTS.glob("*.csv")) < MAX_BYTES


def test_star_schema_keys(marts):
    windows, strategies = marts["dim_time_window"], marts["dim_policy_strategy"]
    assert windows["window_key"].is_unique
    assert strategies["strategy_key"].is_unique
    for fact in ("fact_window_performance", "fact_drift_telemetry"):
        assert set(marts[fact]["window_key"]) <= set(windows["window_key"])
    for fact in ("fact_window_performance", "fact_budget_frontier"):
        assert set(marts[fact]["strategy_key"]) == set(strategies["strategy_key"])
    assert (
        not marts["fact_window_performance"]
        .duplicated(["window_key", "strategy_key", "budget"])
        .any()
    )
    assert (
        not marts["fact_drift_telemetry"]
        .duplicated(["window_key", "entity_type", "entity", "metric"])
        .any()
    )
    assert not marts["fact_budget_frontier"].duplicated(["strategy_key", "budget"]).any()


def test_weekly_facts_add_up_to_the_published_totals(marts):
    keys = marts["dim_policy_strategy"].set_index("strategy_key")["strategy"]
    fact = marts["fact_window_performance"].assign(strategy=lambda d: d["strategy_key"].map(keys))
    totals = fact.groupby(["budget", "strategy"])["total_cost"].sum()
    published = pd.read_csv(RESULTS / "decision_policy_comparison.csv")
    published = published.set_index(["budget", "strategy"])["total_cost"]
    np.testing.assert_allclose(totals.reindex(published.index), published, atol=0.01, rtol=0)


def test_spec_only_uses_columns_that_exist(marts):
    references = re.findall(r"\b((?:dim|fact)_\w+)\[(\w+)\]", SPEC)
    assert len(references) > 30
    for table, column in references:
        assert column in marts[table].columns, f"{table}[{column}]"
    typed = re.findall(r'\{"(\w+)", (?:type|Int64)', SPEC)
    text_tables = ("dim_time_window", "dim_policy_strategy", "fact_drift_telemetry")
    assert sorted(typed) == sorted(c for t in text_tables for c in marts[t].columns)


def test_spec_filter_values_exist(marts):
    drift = marts["fact_drift_telemetry"]
    for column in ("entity_type", "metric", "entity"):
        for value in re.findall(rf'fact_drift_telemetry\[{column}\] = "(\w+)"', SPEC):
            assert value in set(drift[column])


def test_power_bi_project_uses_the_documented_measures():
    model = (PROJECT / "tables" / "Key Measures.tmdl").read_text(encoding="utf-8")
    blocks = "\n\n".join(re.findall(r"```dax\n(.*?)```", SPEC, re.DOTALL))
    documented = dict(re.findall(r"^(\S.*?) =\s(.*?)(?=\n\n|\Z)", blocks, re.DOTALL | re.MULTILINE))
    built = dict(
        re.findall(r"\tmeasure '(.+?)' =\n(.*?)\n\t\t(?:formatString|lineageTag)", model, re.DOTALL)
    )
    assert len(built) == 22
    assert {k: v.split() for k, v in built.items()} == {k: v.split() for k, v in documented.items()}


def test_power_bi_project_has_no_local_path():
    expression = (PROJECT / "expressions.tmdl").read_text(encoding="utf-8")
    assert r'"C:\path\to\shiftguard\results\bi_marts\"' in expression
    for path in (ROOT / "bi").rglob("*"):
        if path.is_file() and path.suffix != ".png" and ".pbi" not in path.parts:
            assert not re.search(r"[A-Za-z]:\\+Users", path.read_text(encoding="utf-8")), path


def test_power_bi_interval_text_matches_the_paired_test():
    page = ROOT / "bi/ShiftGuard.Report/definition/pages/executive/visuals/primary_text"
    tests = pd.read_csv(RESULTS / "paired_tests.csv")
    row = tests[(tests["family"] == "primary") & (tests["metric"] == "cost")].iloc[0]
    assert row["budget"] == 0.05
    expected = f"interval is -${-row['ci_low']:,.0f} to ${row['ci_high']:,.0f}. It includes zero"
    assert expected in (page / "visual.json").read_text(encoding="utf-8")
