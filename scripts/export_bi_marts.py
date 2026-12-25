"""Reshape the result CSVs into a small Power BI star schema in results/bi_marts/.

    uv run python scripts/export_bi_marts.py

Values are copied from results/*.csv, never recomputed from a model.
"""

from pathlib import Path

import pandas as pd

from shiftguard import config
from shiftguard.plots import LABELS

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 5_000_000

# strategy -> (probability used, block rule)
STRATEGIES = {
    "approve_all": ("none", "none"),
    "raw_threshold_0.5": ("raw", "fixed 0.5"),
    "raw_threshold_tuned": ("raw", "tuned fixed threshold"),
    "raw_vor": ("raw", "tuned amount-aware"),
    "raw_vor_untuned": ("raw", "break-even amount-aware"),
    "platt_vor": ("platt", "tuned amount-aware"),
    "isotonic_vor": ("isotonic", "tuned amount-aware"),
    "venn_abers_vor": ("venn_abers", "tuned amount-aware"),
    "venn_abers_vor_untuned": ("venn_abers", "break-even amount-aware"),
    "venn_abers_uncertainty_first": ("venn_abers", "tuned amount-aware"),
}
COST_COLUMNS = [
    "total_cost",
    "net_savings_vs_approve_all",
    "missed_fraud_loss",
    "false_block_cost",
    "review_cost",
    "approve_rate",
    "block_rate",
    "escalate_rate",
    "fraud_caught_rate",
    "false_block_rate",
]


def window_key(name: str) -> int:
    """validation -> 0, test_w0 -> 1, test_w1 -> 2, ..."""
    return 0 if name == "validation" else int(name.removeprefix("test_w")) + 1


def dim_time_window(windows: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    start = splits.set_index("split")["min_transaction_dt"]
    out = windows[["window", "n", "n_fraud", "fraud_rate", "days_covered", "partial_week"]].copy()
    out.insert(0, "window_key", out["window"].map(window_key))
    out["split"] = out["window"].map(lambda w: "validation" if w == "validation" else "test")
    out["window_label"] = [
        "Validation" if w == "validation" else f"Test week {window_key(w) - 1}"
        for w in out["window"]
    ]
    weeks_in = (out["window_key"] - 1).clip(lower=0)
    out["start_transaction_dt"] = out["split"].map(start) + weeks_in * config.WEEK
    return out.rename(columns={"n": "transactions", "n_fraud": "fraud_transactions"})


def dim_policy_strategy() -> pd.DataFrame:
    rows = [
        {
            "strategy_key": key,
            "strategy": name,
            "strategy_label": LABELS[name],
            "probability_source": source,
            "block_rule": rule,
            "uses_analyst_review": rule not in ("none", "fixed 0.5", "tuned fixed threshold"),
            "is_primary": name == "venn_abers_vor",
            "is_primary_comparator": name == "raw_vor",
        }
        for key, (name, (source, rule)) in enumerate(STRATEGIES.items(), start=1)
    ]
    return pd.DataFrame(rows)


def fact_window_performance(weekly: pd.DataFrame, strategy_keys: dict) -> pd.DataFrame:
    out = weekly.rename(columns={"n": "transactions"})
    out.insert(0, "window_key", out["window"].astype(int) + 1)
    out.insert(1, "strategy_key", out["strategy"].map(strategy_keys))
    return out[["window_key", "strategy_key", "budget", "transactions", *COST_COLUMNS]]


def fact_drift_telemetry(windows: pd.DataFrame, features: pd.DataFrame) -> pd.DataFrame:
    """Long format: one row per window, monitored object and metric."""
    parts = []
    measures = ["psi", "ks", "wasserstein_std", "missing_rate_change"]
    long = features.melt(["window", "feature"], measures, "metric", "value")
    parts.append(long.rename(columns={"feature": "entity"}).assign(entity_type="feature"))
    groups = {
        "score": ["score_psi", "score_ks", "score_wasserstein_std"],
        "calibration": [c for c in windows if c.startswith("ece_")],
        "conformal": [c for c in windows if c.startswith("coverage90_")],
        "uncertainty": ["venn_abers_mean_width"],
    }
    prefixes = {"score": "score_", "calibration": "ece_", "conformal": "coverage90_"}
    names = {"calibration": "ece_15bin", "conformal": "coverage", "uncertainty": "mean_width"}
    for kind, columns in groups.items():
        long = windows.melt("window", columns, "source", "value")
        short = (
            long["source"].str.removeprefix(prefixes.get(kind, "")).str.removesuffix("_mean_width")
        )
        long["metric"] = short if kind == "score" else names[kind]
        long["entity"] = "raw_score" if kind == "score" else short
        parts.append(long.assign(entity_type=kind))
    out = pd.concat(parts, ignore_index=True).dropna(subset="value")
    out.insert(0, "window_key", out["window"].map(window_key))
    return out[["window_key", "entity_type", "entity", "metric", "value"]]


def fact_budget_frontier(
    frontier: pd.DataFrame, headline: pd.DataFrame, strategy_keys: dict
) -> pd.DataFrame:
    intervals = headline[["budget", "strategy", "net_savings_ci_low", "net_savings_ci_high"]]
    out = frontier.merge(intervals, on=["budget", "strategy"], how="left", validate="1:1")
    out.insert(0, "strategy_key", out["strategy"].map(strategy_keys))
    out = out.rename(columns={"n": "transactions"})
    columns = ["strategy_key", "budget", "transactions", "cost_per_1000_txns", *COST_COLUMNS]
    return out[[*columns, "block_multiplier", "net_savings_ci_low", "net_savings_ci_high"]]


def build_marts(results: Path) -> dict[str, pd.DataFrame]:
    def read(name: str) -> pd.DataFrame:
        return pd.read_csv(results / f"{name}.csv")

    windows = read("drift_monitoring_windows")
    strategies = dim_policy_strategy()
    keys = dict(zip(strategies["strategy"], strategies["strategy_key"], strict=True))
    return {
        "dim_time_window": dim_time_window(windows, read("split_summary")),
        "dim_policy_strategy": strategies,
        "fact_window_performance": fact_window_performance(read("decision_policy_by_window"), keys),
        "fact_drift_telemetry": fact_drift_telemetry(windows, read("feature_drift")),
        "fact_budget_frontier": fact_budget_frontier(
            read("budget_frontier"), read("decision_policy_comparison"), keys
        ),
    }


def main() -> None:
    results = ROOT / "results"
    out_dir = results / "bi_marts"
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for name, table in build_marts(results).items():
        path = out_dir / f"{name}.csv"
        table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
        total += path.stat().st_size
        print(f"{name}: {len(table)} rows")
    if total > MAX_BYTES:
        raise SystemExit(f"BI marts are {total:,} bytes, over the 5 MB limit")
    print(f"Total {total / 1024:.0f} KB")


if __name__ == "__main__":
    main()
