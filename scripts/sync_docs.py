"""Fill the result tables in README.md and docs/MODEL_CARD.md from results/*.csv.

    uv run python scripts/sync_docs.py

Tables sit between <!-- BEGIN:name --> and <!-- END:name --> markers. tests/test_docs.py fails if a
table, or a headline number in the text, no longer matches the CSVs.
"""

import re
from pathlib import Path

import pandas as pd

from shiftguard.plots import LABELS

ROOT = Path(__file__).resolve().parents[1]
DOCS = (ROOT / "README.md", ROOT / "docs" / "MODEL_CARD.md")
MAIN_STRATEGIES = [
    "raw_threshold_0.5",
    "raw_threshold_tuned",
    "raw_vor",
    "platt_vor",
    "isotonic_vor",
    "venn_abers_vor",
    "venn_abers_uncertainty_first",
]


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / f"{name}.csv")


def markdown(header: list[str], rows: list[list[str]]) -> str:
    align = ["---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(r) + " |" for r in [header, align, *rows])


def money(value: float) -> str:
    return f"-${-value:,.0f}" if value < 0 else f"${value:,.0f}"


def p_value(value: float) -> str:
    return "<0.0001" if value < 1e-4 else f"{value:.4f}"


def window_name(row: pd.Series) -> str:
    name = row["window"].replace("test_w", "Test week ").replace("validation", "Validation")
    return f"{name} (partial, {row['days_covered']:.1f} days)" if row["partial_week"] else name


def splits() -> str:
    rows = [
        [
            r["split"].capitalize(),
            f"{r['n_rows']:,}",
            f"{r['n_fraud']:,.0f}",
            f"{r['fraud_rate']:.2%}",
            f"{r['days_covered']:.1f}",
        ]
        for _, r in read("split_summary").iterrows()
    ]
    return markdown(["Split", "Transactions", "Fraud", "Fraud rate", "Days"], rows)


def calibration() -> str:
    metrics = {"brier": ".5f", "log_loss": ".5f", "ece_15bin": ".5f", "pr_auc": ".4f"}
    metrics |= {"roc_auc": ".4f"}
    rows = [
        [LABELS[r["method"]], *(format(r[m], f) for m, f in metrics.items())]
        for _, r in read("calibration_comparison").iterrows()
    ]
    return markdown(["Method", "Brier", "Log-loss", "ECE", "PR-AUC", "ROC-AUC"], rows)


def policy() -> str:
    table = read("decision_policy_comparison").set_index(["strategy", "budget"])
    rows = [
        [LABELS[s], *(money(table.loc[(s, b), "net_savings_vs_approve_all"]) for b in budgets)]
        for budgets in [(0.02, 0.05, 0.10)]
        for s in MAIN_STRATEGIES
    ]
    return markdown(["Strategy", "2% budget", "5% budget", "10% budget"], rows)


def paired() -> str:
    table = read("paired_tests")
    table = table[(table["metric"] == "cost") & (table["budget"] == 0.05)]
    table = table[table["strategy_a"] == "venn_abers_vor"].set_index("strategy_b")
    rows = []
    for name in ("raw_vor", "platt_vor", "isotonic_vor", "raw_threshold_tuned", "approve_all"):
        r = table.loc[name]
        label = LABELS[name] + (" (primary)" if r["family"] == "primary" else "")
        rows.append(
            [
                label,
                money(r["difference_b_minus_a"]),
                f"{money(r['ci_low'])} to {money(r['ci_high'])}",
                f"{r['windows_a_better']:.0f} of {r['windows_total']:.0f}",
                p_value(r["p_daily_sign_flip"]),
                p_value(r["p_holm"]),
                p_value(r["p_weekly_exact"]),
            ]
        )
    header = ["Compared with", "Venn-Abers cheaper by", "95% CI", "Weeks cheaper"]
    return markdown([*header, "Daily p", "Holm p", "Exact weekly p"], rows)


def drift() -> str:
    rows = [
        [
            window_name(r),
            f"{r['n']:,}",
            f"{r['fraud_rate']:.2%}",
            f"{r['max_feature_psi']:.3f}",
            f"{r['score_psi']:.4f}",
            f"{r['ece_raw']:.5f}",
            f"{r['ece_venn_abers']:.5f}",
            "n/a"
            if pd.isna(r["ece_venn_abers_adaptive"])
            else f"{r['ece_venn_abers_adaptive']:.5f}",
        ]
        for _, r in read("drift_monitoring_windows").iterrows()
    ]
    header = ["Window", "Transactions", "Fraud rate", "Max feature PSI", "Score PSI"]
    return markdown([*header, "ECE raw", "ECE Venn-Abers", "ECE weekly refit"], rows)


def conformal() -> str:
    table = read("conformal_coverage")
    rows = [
        [
            (
                f"{'Class-conditional' if r['variant'] == 'mondrian' else 'Split'}, "
                f"{r['target_coverage']:.0%} target"
            ),
            f"{r['coverage']:.1%}",
            f"{r['coverage_legit']:.1%}",
            f"{r['coverage_fraud']:.1%}",
            f"{r['ambiguous_rate']:.1%}",
        ]
        for _, r in table[table["window"] == "test_all"].iterrows()
    ]
    return markdown(["Method", "Overall", "Legitimate", "Fraud", "Sets with both labels"], rows)


def recalibration() -> str:
    table = read("adaptive_recalibration")
    table = table[table["window"] == "test_all"]
    rows = [
        [
            "Static (never refitted)"
            if r["arm"] == "static"
            else f"Weekly refit, labels {r['arm'].split('_')[-1].removesuffix('d')} days late",
            f"{r['brier']:.5f}",
            f"{r['log_loss']:.5f}",
            f"{r['ece_15bin']:.5f}",
            money(r["total_cost_at_5pct_budget"]),
        ]
        for _, r in table.iterrows()
    ]
    return markdown(["Calibrator", "Brier", "Log-loss", "ECE", "Cost at 5% budget"], rows)


TABLES = {
    f.__name__: f for f in (splits, calibration, policy, paired, drift, conformal, recalibration)
}


def sync(text: str) -> str:
    """Return `text` with every marked table regenerated."""

    def replace(match: re.Match) -> str:
        name = match.group(1)
        return f"<!-- BEGIN:{name} -->\n{TABLES[name]()}\n<!-- END:{name} -->"

    return re.sub(r"<!-- BEGIN:(\w+) -->.*?<!-- END:\1 -->", replace, text, flags=re.DOTALL)


def main() -> None:
    for path in DOCS:
        path.write_text(sync(path.read_text(encoding="utf-8")), encoding="utf-8", newline="\n")
        print(f"Synced {path.name}")


if __name__ == "__main__":
    main()
