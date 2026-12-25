"""Static charts. Every chart is drawn from the CSVs in the output folder, never from memory."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID, NEUTRAL = "#191919", "#666666", "#e6e6e6", "#9c9c9c"
LABELS = {
    "raw": "Uncalibrated",
    "platt": "Platt",
    "isotonic": "Isotonic",
    "venn_abers": "Venn-Abers",
    "venn_abers_adaptive": "Venn-Abers, weekly refit",
    "approve_all": "Approve all",
    "raw_threshold_0.5": "Raw score > 0.5",
    "raw_threshold_tuned": "Raw score, tuned threshold",
    "raw_vor": "Uncalibrated + VoR",
    "raw_vor_untuned": "Uncalibrated + VoR (untuned)",
    "platt_vor": "Platt + VoR",
    "isotonic_vor": "Isotonic + VoR",
    "venn_abers_vor": "Venn-Abers + VoR",
    "venn_abers_vor_untuned": "Venn-Abers + VoR (untuned)",
    "venn_abers_uncertainty_first": "Venn-Abers + VoR, uncertain first",
}
STYLE = {
    "font.family": "sans-serif",
    "font.size": 10,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.titlecolor": INK,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "lines.markersize": 7,
    "savefig.dpi": 160,
}


def _save(fig, out: Path, name: str, synthetic: bool) -> None:
    if synthetic:
        fig.text(0.5, 0.5, "SYNTHETIC DATA", fontsize=40, color="#cccccc", ha="center", rotation=20)
    fig.savefig(out / f"{name}.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _week_labels(windows: pd.Series, partial: pd.Series) -> list[str]:
    names = [w.replace("test_w", "Test wk ").replace("validation", "Validation") for w in windows]
    return [f"{n}\n(partial)" if p else n for n, p in zip(names, partial, strict=True)]


def reliability(out: Path):
    bins = pd.read_csv(out / "reliability_bins.csv")
    ece = pd.read_csv(out / "calibration_comparison.csv").set_index("method")["ece_15bin"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.6), sharex=True, sharey=True)
    positive = bins[["mean_predicted", "observed_rate"]].to_numpy()
    low = max(positive[positive > 0].min() * 0.7, 1e-5)
    for ax, (method, rows) in zip(axes, bins.groupby("method", sort=False), strict=True):
        ax.plot([low, 1], [low, 1], color=NEUTRAL, lw=1.2, ls="--")
        ax.plot(rows["mean_predicted"], rows["observed_rate"], "o-", color=BLUE, mec="white")
        ax.set(xscale="log", yscale="log", xlim=(low, 1), ylim=(low, 1))
        ax.set_title(f"{LABELS[method]}  (ECE {ece[method]:.4f})", fontsize=10.5)
        ax.set_xlabel("Mean predicted probability")
    axes[0].set_ylabel("Observed fraud rate")
    fig.suptitle(
        "Reliability on the OOT Drift Test, 15 equal-size bins (dashed line = perfect)",
        x=0.07, ha="left", y=1.04, fontweight="bold", color=INK,
    )  # fmt: skip
    return fig


def calibration_decay(out: Path):
    d = pd.read_csv(out / "drift_monitoring_windows.csv")
    x = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    series = {"raw": NEUTRAL, "venn_abers": BLUE, "venn_abers_adaptive": ORANGE}
    for name, color in series.items():
        ax.plot(x, d[f"ece_{name}"], "o-", color=color, mec="white", label=LABELS[name])
    ax.set_xticks(x, _week_labels(d["window"], d["partial_week"]))
    ax.set(ylim=(0, None), ylabel="ECE (15 bins, lower is better)")
    ax.set_title("Calibration error by out-of-time window")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3)
    return fig


def policy_savings(out: Path):
    d = pd.read_csv(out / "decision_policy_comparison.csv")
    d = d[(d["budget"] == 0.05) & (d["strategy"] != "approve_all")]
    d = d.sort_values("net_savings_vs_approve_all")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    value = d["net_savings_vs_approve_all"] / 1000
    error = np.abs(
        d[["net_savings_ci_low", "net_savings_ci_high"]].T.to_numpy() / 1000 - value.to_numpy()
    )
    colors = [BLUE if s == "venn_abers_vor" else "#b9cfe8" for s in d["strategy"]]
    y = np.arange(len(d))
    ax.barh(y, value, height=0.6, color=colors)
    ax.errorbar(value, y, xerr=error, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3)
    right = d["net_savings_ci_high"].max() / 1000
    for yi, v in zip(y, value, strict=True):
        ax.text(right * 1.03, yi, f"${v:,.1f}k", va="center", color=INK)
    ax.set_yticks(y, [LABELS[s] for s in d["strategy"]], color=INK)
    ax.set(xlabel="Net saving vs approving everything, thousand USD (assumed cost matrix)")
    ax.set_xlim(min(0, d["net_savings_ci_low"].min() / 1000), right * 1.15)
    ax.grid(axis="y", visible=False)
    ax.set_title("Net saving at a 5% review budget, with 95% block-bootstrap intervals")
    return fig


def budget_frontier(out: Path):
    d = pd.read_csv(out / "budget_frontier.csv")
    fig, ax = plt.subplots(figsize=(8, 4.4))
    series = {
        "raw_threshold_tuned": NEUTRAL,
        "raw_vor": ORANGE,
        "platt_vor": AQUA,
        "venn_abers_vor": BLUE,
    }
    for name, color in series.items():
        rows = d[d["strategy"] == name]
        ax.plot(
            100 * rows["budget"], rows["cost_per_1000_txns"], color=color, label=LABELS[name],
            ls="--" if name == "raw_threshold_tuned" else "-",
        )  # fmt: skip
    ax.set(
        xlabel="Analyst review budget (% of weekly transactions)",
        ylabel="Realised cost per 1,000 transactions (USD)",
        ylim=(0, None),
        xticks=range(0, 21, 2),
    )
    ax.set_title("Cost against analyst capacity on the OOT Drift Test")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2)
    return fig


def conformal_coverage(out: Path):
    d = pd.read_csv(out / "conformal_coverage.csv")
    d = d[(d["alpha"] == 0.1) & (d["window"] != "test_all")]
    partial = pd.read_csv(out / "drift_monitoring_windows.csv")["partial_week"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True)
    titles = {"split": "Split conformal", "mondrian": "Class-conditional (Mondrian)"}
    for ax, (variant, title) in zip(axes, titles.items(), strict=True):
        rows = d[d["variant"] == variant].reset_index(drop=True)
        ax.axhline(0.9, color=INK, lw=1.2, ls="--")
        ax.plot(
            rows.index, rows["coverage_legit"], "o-", color=BLUE, mec="white", label="Legitimate"
        )
        ax.plot(rows.index, rows["coverage_fraud"], "o-", color=ORANGE, mec="white", label="Fraud")
        ax.set_xticks(rows.index, _week_labels(rows["window"], partial))
        ax.set_title(title, fontsize=11)
    axes[0].set(ylim=(0, 1.03), ylabel="Empirical coverage")
    axes[0].legend(loc="center left")
    fig.suptitle(
        "90% conformal coverage by class over time (dashed line = target)",
        x=0.07, ha="left", y=1.02, fontweight="bold", color=INK,
    )  # fmt: skip
    return fig


def feature_drift_heatmap(out: Path):
    d = pd.read_csv(out / "feature_drift.csv")
    table = d.pivot(index="feature", columns="window", values="psi")
    table = table[["validation", *sorted(c for c in table if c != "validation")]]
    table = table.loc[table.max(axis=1).sort_values(ascending=False).index[:15]]
    partial = pd.read_csv(out / "drift_monitoring_windows.csv")["partial_week"]
    fig, ax = plt.subplots(figsize=(8, 5.6))
    top = max(0.25, table.to_numpy().max())
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("blues", ["#f3f8fe", "#0f4c96"])
    ax.imshow(table, aspect="auto", cmap=cmap, vmin=0, vmax=top)
    for i, j in np.ndindex(table.shape):
        value = table.iat[i, j]
        ax.text(
            j, i, f"{value:.2f}", ha="center", va="center", fontsize=9,
            color="white" if value > 0.55 * top else INK,
        )  # fmt: skip
    ax.set_xticks(range(table.shape[1]), _week_labels(pd.Series(table.columns), partial))
    ax.set_yticks(range(len(table)), table.index)
    ax.grid(visible=False)
    ax.tick_params(length=0)
    ax.set_title("PSI against Train, 15 most-shifted monitored features (> 0.2 = major shift)")
    return fig


def venn_abers_width(out: Path):
    d = pd.read_csv(out / "drift_monitoring_windows.csv")
    x = np.arange(len(d))
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.7))
    panels = {
        "venn_abers_mean_width": "Mean Venn-Abers interval width (p1 - p0)",
        "score_psi": "Score PSI against Calibration",
    }
    for ax, (column, title) in zip(axes, panels.items(), strict=True):
        ax.bar(x, d[column], width=0.55, color=BLUE)
        for xi, v in zip(x, d[column], strict=True):
            ax.text(xi, v, f"{v:.5f}", ha="center", va="bottom", color=INK, fontsize=9)
        ax.set_xticks(x, _week_labels(d["window"], d["partial_week"]))
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=11)
        ax.margins(y=0.15)
    return fig


CHARTS = {
    "reliability_curves": reliability,
    "calibration_decay": calibration_decay,
    "policy_savings": policy_savings,
    "budget_frontier": budget_frontier,
    "conformal_coverage": conformal_coverage,
    "feature_drift_heatmap": feature_drift_heatmap,
    "uncertainty_and_score_drift": venn_abers_width,
}


def draw_all(out: Path) -> None:
    synthetic = json.loads((out / "run_info.json").read_text(encoding="utf-8"))["synthetic_data"]
    with plt.rc_context(STYLE):
        for name, draw in CHARTS.items():
            _save(draw(out), out, name, synthetic)
