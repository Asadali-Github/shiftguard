"""Run the full ShiftGuard experiment and write every table, chart and the summary report.

    uv run python scripts/run_experiment.py                      # real data, writes results/
    uv run python scripts/run_experiment.py --db <ci.duckdb> --out <tmp dir>   # synthetic smoke

Order of use: Train -> Calibration -> OOT Validation (policy tuning) -> OOT Drift Test (once).
"""

import argparse
import json
import time
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd

from shiftguard import config, drift, metrics, plots, policy, report, stats
from shiftguard.calibration import (
    IsotonicCalibrator,
    PlattCalibrator,
    VennAbersCalibrator,
    VennAbersOutput,
)
from shiftguard.conformal import ConformalClassifier, coverage_summary
from shiftguard.data import (
    CategoryEncoder,
    feature_columns,
    load_mart,
    load_split_summary,
    trailing_holdout_mask,
)
from shiftguard.model import gain_importance, train_model
from shiftguard.recalibration import adaptive_venn_abers
from shiftguard.serving import ServingBundle, policy_settings

ROOT = Path(__file__).resolve().parents[1]

# Policy strategy -> which probability it uses. All of these share one cost function and budget.
VOR_STRATEGIES = {
    "raw_vor": "raw",
    "platt_vor": "platt",
    "isotonic_vor": "isotonic",
    "venn_abers_vor": "venn_abers",
}
PRIMARY = "venn_abers_vor"
PRIMARY_COMPARATOR = "raw_vor"
CALIBRATORS = ("raw", "platt", "isotonic", "venn_abers")


@dataclass
class Part:
    """One evaluation split with everything the policy and metrics need."""

    y: np.ndarray
    amount: np.ndarray
    dt: np.ndarray
    week: np.ndarray
    raw: np.ndarray
    probs: dict[str, np.ndarray]
    va: VennAbersOutput

    @property
    def day(self) -> np.ndarray:
        """Day blocks counted from the first transaction of the split."""
        return ((self.dt - self.dt.min()) // config.DAY).astype(int)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------------------------
# Fitting
# --------------------------------------------------------------------------------------------
def fit_and_score(frame: pd.DataFrame, params: dict | None):
    """Train on Train only and return raw scores for every row."""
    columns = feature_columns(frame)
    train = frame[frame["split"] == "train"]
    encoder = CategoryEncoder().fit(train, columns)
    x = encoder.transform(frame, columns)
    is_train = (frame["split"] == "train").to_numpy()
    holdout = trailing_holdout_mask(
        train["transaction_dt"].to_numpy(), config.TRAIN_HOLDOUT_FRACTION
    )
    model = train_model(
        x[is_train], train["is_fraud"].to_numpy(), holdout, list(encoder.levels), params
    )
    scores = np.empty(len(frame))
    scores[is_train] = np.nan  # in-sample scores are never used
    scores[~is_train] = model.predict(x[~is_train], num_threads=config.LGBM_PARAMS["num_threads"])
    return model, encoder, scores, int(holdout.sum())


def make_part(frame: pd.DataFrame, scores: np.ndarray, split: str, calibrators: dict) -> Part:
    mask = (frame["split"] == split).to_numpy()
    rows, raw = frame[mask], scores[mask]
    va = calibrators["venn_abers"].predict_interval(raw)
    return Part(
        y=rows["is_fraud"].to_numpy().astype(int),
        amount=rows["amount"].to_numpy(),
        dt=rows["transaction_dt"].to_numpy(),
        week=rows["week_index"].to_numpy(),
        raw=raw,
        probs={
            "raw": raw,
            "platt": calibrators["platt"].predict(raw),
            "isotonic": calibrators["isotonic"].predict(raw),
            "venn_abers": va.p,
        },
        va=va,
    )


# --------------------------------------------------------------------------------------------
# Calibration quality
# --------------------------------------------------------------------------------------------
def calibration_tables(test: Part, day_counts: np.ndarray):
    overall, weekly, bins, samples = [], [], [], {}
    n_per_day = np.bincount(test.day, minlength=day_counts.shape[1])
    for name, p in test.probs.items():
        evaluator = metrics.SortedEvaluator(test.y, p)
        boot = {"ece_15bin": [], "pr_auc": [], "roc_auc": []}
        for counts in day_counts:
            weight = counts[test.day]
            boot["ece_15bin"].append(evaluator.ece(weight))
            pr_auc, roc_auc = evaluator.ranking(weight)
            boot["pr_auc"].append(pr_auc)
            boot["roc_auc"].append(roc_auc)
        for metric, per_row in (("brier", metrics.brier), ("log_loss", metrics.log_loss)):
            per_day = np.bincount(test.day, per_row(test.y, p), minlength=day_counts.shape[1])
            boot[metric] = (day_counts @ per_day) / (day_counts @ n_per_day)
        samples[name] = {k: np.asarray(v) for k, v in boot.items()}
        row = {"method": name} | metrics.summarise(test.y, p)
        for metric in ("brier", "log_loss", "ece_15bin", "pr_auc", "roc_auc"):
            low, high = stats.percentile_ci(samples[name][metric])
            row |= {f"{metric}_ci_low": low, f"{metric}_ci_high": high}
        overall.append(row)
        for week in np.unique(test.week):
            m = test.week == week
            weekly.append(
                {"window": week, "method": name, "n": int(m.sum())}
                | metrics.summarise(test.y[m], p[m])
            )
        bins += [{"method": name} | b for b in metrics.reliability_bins(test.y, p)]
    return pd.DataFrame(overall), pd.DataFrame(weekly), pd.DataFrame(bins), samples


# --------------------------------------------------------------------------------------------
# Decision policy
# --------------------------------------------------------------------------------------------
def uncertainty_masks(part: Part, conformal: dict[float, ConformalClassifier]) -> dict:
    p = part.probs["venn_abers"]
    return {
        alpha: policy.uncertain_mask(part.va.p0, part.va.p1, c.predict_set(p), part.amount)
        for alpha, c in conformal.items()
    }


def run_policies(val: Part, test: Part, conformal: dict):
    """Tune on validation, then apply once to test. Returns test actions and tuning log."""
    val_masks, test_masks = uncertainty_masks(val, conformal), uncertainty_masks(test, conformal)
    actions, tuning, chosen = {}, [], {}
    threshold = policy.tune_score_threshold(val.raw, val.y, val.amount)
    no_review = {
        "approve_all": np.full(len(test.y), policy.APPROVE),
        "raw_threshold_0.5": np.where(test.raw > 0.5, policy.BLOCK, policy.APPROVE),
        "raw_threshold_tuned": np.where(test.raw > threshold, policy.BLOCK, policy.APPROVE),
    }
    for budget in config.FRONTIER_BUDGETS:
        actions |= {(budget, name): a for name, a in no_review.items()}
        for name, prob in VOR_STRATEGIES.items():
            params, trials = policy.tune_policy(
                val.probs[prob], val.y, val.amount, val.week, budget
            )
            chosen[budget, name] = params
            tuning += [{"budget": budget, "strategy": name} | t for t in trials]
            args = (test.probs[prob], test.amount, test.week, budget)
            actions[budget, name] = policy.decide(*args, params.block_multiplier)
            if name in (PRIMARY, PRIMARY_COMPARATOR):
                actions[budget, f"{name}_untuned"] = policy.decide(*args)
        name = "venn_abers_uncertainty_first"
        params, trials = policy.tune_policy(
            val.probs["venn_abers"], val.y, val.amount, val.week, budget, val_masks
        )
        chosen[budget, name] = params
        tuning += [{"budget": budget, "strategy": name} | t for t in trials]
        actions[budget, name] = policy.decide(
            test.probs["venn_abers"],
            test.amount,
            test.week,
            budget,
            params.block_multiplier,
            test_masks[params.priority_alpha],
        )
    tuning = pd.DataFrame(tuning)
    best = [
        chosen[b, s] == policy.PolicyParams(m, None if pd.isna(a) else a)
        for b, s, m, a in zip(
            tuning["budget"],
            tuning["strategy"],
            tuning["block_multiplier"],
            tuning["priority_alpha"],
            strict=True,
        )
    ]
    tuning["selected"] = best
    return actions, tuning.rename(columns={"cost": "validation_cost"}), chosen, threshold


def policy_row(actions: np.ndarray, part: Part, mask: np.ndarray | None = None) -> dict:
    m = np.ones(len(part.y), dtype=bool) if mask is None else mask
    a, y, amount = actions[m], part.y[m], part.amount[m]
    cost = policy.realised_cost(a, y, amount).sum()
    approve_all = (y * amount).sum()
    fraud = y == 1
    return {
        "n": len(y),
        "total_cost": cost,
        "net_savings_vs_approve_all": approve_all - cost,
        "savings_pct_of_fraud_loss": 100 * (approve_all - cost) / approve_all,
        "cost_per_1000_txns": 1000 * cost / len(y),
        "missed_fraud_loss": (y * amount)[a == policy.APPROVE].sum(),
        "false_block_cost": ((1 - y) * policy.false_positive_cost(amount))[a == policy.BLOCK].sum(),
        "review_cost": config.REVIEW_COST * (a == policy.ESCALATE).sum(),
        "approve_rate": (a == policy.APPROVE).mean(),
        "block_rate": (a == policy.BLOCK).mean(),
        "escalate_rate": (a == policy.ESCALATE).mean(),
        "fraud_caught_rate": (a[fraud] != policy.APPROVE).mean(),
        "false_block_rate": (a[~fraud] == policy.BLOCK).mean(),
    }


def daily_cost(actions: np.ndarray, part: Part, n_days: int) -> np.ndarray:
    cost = policy.realised_cost(actions, part.y, part.amount)
    return np.bincount(part.day, cost, minlength=n_days)


def policy_tables(actions: dict, test: Part, chosen: dict, day_counts: np.ndarray):
    n_days = day_counts.shape[1]
    headline, weekly, frontier = [], [], []
    for (budget, name), a in actions.items():
        params = chosen.get((budget, name))
        meta = {
            "budget": budget,
            "strategy": name,
            "block_multiplier": params.block_multiplier if params else np.nan,
            "priority_alpha": params.priority_alpha if params else np.nan,
        }
        row = policy_row(a, test)
        frontier.append(meta | row)
        if budget not in config.HEADLINE_BUDGETS:
            continue
        saved = daily_cost(actions[budget, "approve_all"], test, n_days) - daily_cost(
            a, test, n_days
        )
        low, high = stats.percentile_ci(day_counts @ saved)
        row |= {"net_savings_ci_low": low, "net_savings_ci_high": high}
        headline.append(meta | row)
        for week in np.unique(test.week):
            weekly.append(
                {"window": week, "budget": budget, "strategy": name}
                | policy_row(a, test, test.week == week)
            )
    return pd.DataFrame(headline), pd.DataFrame(weekly), pd.DataFrame(frontier)


# --------------------------------------------------------------------------------------------
# Conformal, drift and recalibration
# --------------------------------------------------------------------------------------------
def conformal_table(cal: Part, val: Part, test: Part) -> pd.DataFrame:
    rows = []
    for alpha in config.CONFORMAL_ALPHAS:
        for mondrian in (False, True):
            c = ConformalClassifier(alpha, mondrian).fit(cal.raw, cal.y)
            blocks = [("validation", val, slice(None)), ("test_all", test, slice(None))]
            blocks += [(f"test_w{w}", test, test.week == w) for w in np.unique(test.week)]
            for label, part, m in blocks:
                rows.append(
                    {
                        "variant": "mondrian" if mondrian else "split",
                        "alpha": alpha,
                        "target_coverage": 1 - alpha,
                        "window": label,
                        "n": len(part.y[m]),
                    }
                    | coverage_summary(c.predict_set(part.raw[m]), part.y[m])
                )
    return pd.DataFrame(rows)


def drift_tables(frame, features, cal: Part, val: Part, test: Part, coverage, adaptive_p):
    """Features compare with Train, scores with Calibration. Validation is a baseline row."""
    reference = frame[frame["split"] == "train"]
    summary, details = [], []
    blocks = [("validation", val, slice(None))]
    blocks += [(f"test_w{w}", test, test.week == w) for w in np.unique(test.week)]
    for label, part, m in blocks:
        split = "validation" if label == "validation" else "test"
        current = frame[frame["split"] == split][m]
        table = drift.feature_drift(reference, current, features)
        details.append(table.assign(window=label))
        score = drift.compare(cal.raw, part.raw[m])
        days = (part.dt[m].max() - part.dt[m].min()) / config.DAY
        row = {
            "window": label,
            "n": len(part.y[m]),
            "n_fraud": int(part.y[m].sum()),
            "days_covered": days,
            "partial_week": label != "validation" and days < 6.9,
            "fraud_rate": part.y[m].mean(),
            "max_feature_psi": table["psi"].max(),
            "top_drift_feature": table.loc[table["psi"].idxmax(), "feature"],
            "n_features_psi_above_0.2": int((table["psi"] > drift.PSI_ALERT).sum()),
            "n_features_monitored": len(features),
            "median_feature_ks": table["ks"].median(),
            "median_feature_wasserstein_std": table["wasserstein_std"].median(),
            "score_psi": score["psi"],
            "score_ks": score["ks"],
            "score_wasserstein_std": score["wasserstein_std"],
        }
        for name in CALIBRATORS:
            row[f"ece_{name}"] = metrics.ece(part.y[m], part.probs[name][m])
        row["ece_venn_abers_adaptive"] = (
            metrics.ece(part.y[m], adaptive_p[m]) if split == "test" else np.nan
        )
        row["venn_abers_mean_width"] = part.va.width[m].mean()
        for variant in ("split", "mondrian"):
            c = coverage[
                (coverage["variant"] == variant)
                & (coverage["alpha"] == config.PRIMARY_ALPHA)
                & (coverage["window"] == label)
            ].iloc[0]
            row[f"coverage90_{variant}"] = c["coverage"]
            row[f"coverage90_{variant}_fraud"] = c["coverage_fraud"]
        summary.append(row)
    return pd.DataFrame(summary), pd.concat(details, ignore_index=True)


def rolling_ece(test: Part, adaptive_p: np.ndarray, span_days: int = 7) -> pd.DataFrame:
    """ECE over a trailing 7-day window, moved forward one day at a time."""
    rows = []
    series = test.probs | {"venn_abers_adaptive": adaptive_p}
    for end in range(span_days, int(test.day.max()) + 1):
        m = (test.day >= end - span_days) & (test.day < end)
        rows += [
            {"end_day": end, "method": name, "n": int(m.sum()), "ece": metrics.ece(test.y[m], p[m])}
            for name, p in series.items()
        ]
    return pd.DataFrame(rows)


def recalibration_tables(frame, scores, test: Part, params: policy.PolicyParams, bounds):
    """Compare static Venn-Abers with weekly refits under several label delays."""
    test_mask = (frame["split"] == "test").to_numpy()
    labelled = frame["is_fraud"].to_numpy().astype(int)
    dt = frame["transaction_dt"].to_numpy()
    scored = ~np.isnan(scores)
    outputs = {"static": test.va}
    sizes = {}
    for delay in config.LABEL_DELAYS_DAYS:
        name = f"adaptive_delay_{delay}d"
        outputs[name], sizes[name] = adaptive_venn_abers(
            scores[scored],
            labelled[scored],
            dt[scored],
            test_mask[scored],
            test.week,
            bounds["test_start"],
            delay,
            bounds["calibration_span"],
        )
    rows, actions = [], {}
    for name, out in outputs.items():
        actions[name] = policy.decide(
            out.p, test.amount, test.week, config.PRIMARY_BUDGET, params.block_multiplier
        )
        cost = policy.realised_cost(actions[name], test.y, test.amount)
        blocks = [("test_all", np.ones(len(test.y), dtype=bool))]
        blocks += [(f"test_w{w}", test.week == w) for w in np.unique(test.week)]
        for label, m in blocks:
            week_sizes = sizes.get(name)
            is_week = week_sizes and label != "test_all"
            rows.append(
                {
                    "arm": name,
                    "window": label,
                    "n_recalibration_rows": week_sizes[int(label[-1])] if is_week else np.nan,
                    "total_cost_at_5pct_budget": cost[m].sum(),
                    "mean_width": out.width[m].mean(),
                }
                | metrics.summarise(test.y[m], out.p[m])
            )
    table = pd.DataFrame(rows)
    static = table[table["arm"] == "static"].set_index("window")
    for metric in ("brier", "log_loss", "ece_15bin"):
        table[f"{metric}_lift"] = table["window"].map(static[metric]) - table[metric]
    table["cost_saving_vs_static"] = (
        table["window"].map(static["total_cost_at_5pct_budget"])
        - table["total_cost_at_5pct_budget"]
    )
    return table, outputs, actions


# --------------------------------------------------------------------------------------------
# Paired tests
# --------------------------------------------------------------------------------------------
def paired_row(family, metric, budget, a, b, day_diff, week_diff, ci) -> dict:
    """Difference is b minus a, so a positive value means `a` is better (lower is better)."""
    return {
        "family": family,
        "metric": metric,
        "budget": budget,
        "strategy_a": a,
        "strategy_b": b,
        "difference_b_minus_a": day_diff.sum() if metric == "cost" else np.nan,
        "ci_low": ci[0],
        "ci_high": ci[1],
        "windows_a_better": int((week_diff > 0).sum()),
        "windows_tied": int((week_diff == 0).sum()),
        "windows_total": len(week_diff),
        "p_weekly_exact": stats.sign_flip_p_value(week_diff),
        "p_daily_sign_flip": stats.sign_flip_p_value(day_diff) if len(day_diff) else np.nan,
    }


def paired_tests(actions, test: Part, day_counts, calibration_samples, recalibration):
    n_days = day_counts.shape[1]
    weeks = np.unique(test.week)
    n_per_day = np.bincount(test.day, minlength=n_days)
    rows = []

    def add_cost(family, budget, name_a, name_b, act_a, act_b):
        diff = policy.realised_cost(act_b, test.y, test.amount) - policy.realised_cost(
            act_a, test.y, test.amount
        )
        daily = np.bincount(test.day, diff, minlength=n_days)
        weekly = np.array([diff[test.week == w].sum() for w in weeks])
        ci = stats.percentile_ci(day_counts @ daily)
        rows.append(paired_row(family, "cost", budget, name_a, name_b, daily, weekly, ci))

    def add_proper_score(family, metric, name_a, name_b, p_a, p_b):
        score = {"brier": metrics.brier, "log_loss": metrics.log_loss}[metric]
        diff = score(test.y, p_b) - score(test.y, p_a)
        daily = np.bincount(test.day, diff, minlength=n_days)
        weekly = np.array([diff[test.week == w].mean() for w in weeks])
        ci = stats.percentile_ci((day_counts @ daily) / (day_counts @ n_per_day))
        row = paired_row(family, metric, np.nan, name_a, name_b, daily, weekly, ci)
        rows.append(row | {"difference_b_minus_a": diff.mean()})

    def add_ece(family, name_a, name_b, p_a, p_b, ci):
        weekly = np.array(
            [
                metrics.ece(test.y[m], p_b[m]) - metrics.ece(test.y[m], p_a[m])
                for m in (test.week == w for w in weeks)
            ]
        )
        # ECE is not a sum over days, so only the exact weekly test applies.
        row = paired_row(family, "ece_15bin", np.nan, name_a, name_b, np.array([]), weekly, ci)
        difference = metrics.ece(test.y, p_b) - metrics.ece(test.y, p_a)
        rows.append(row | {"difference_b_minus_a": difference})

    primary = (config.PRIMARY_BUDGET, PRIMARY_COMPARATOR)
    others = [n for b, n in actions if b == config.PRIMARY_BUDGET and n != PRIMARY]
    for budget in config.HEADLINE_BUDGETS:
        for other in others:
            family = "primary" if (budget, other) == primary else "policy_cost"
            add_cost(
                family, budget, PRIMARY, other, actions[budget, PRIMARY], actions[budget, other]
            )
    p = test.probs
    for other in ("raw", "platt", "isotonic"):
        for metric in ("brier", "log_loss"):
            add_proper_score("calibration", metric, "venn_abers", other, p["venn_abers"], p[other])
        gap = calibration_samples[other]["ece_15bin"]
        gap = gap - calibration_samples["venn_abers"]["ece_15bin"]
        add_ece(
            "calibration", "venn_abers", other, p["venn_abers"], p[other], stats.percentile_ci(gap)
        )
    outputs, arm_actions = recalibration
    static_ece = metrics.SortedEvaluator(test.y, outputs["static"].p)
    for arm in outputs:
        if arm == "static":
            continue
        add_cost(
            "recalibration",
            config.PRIMARY_BUDGET,
            arm,
            "static",
            arm_actions[arm],
            arm_actions["static"],
        )
        for metric in ("brier", "log_loss"):
            add_proper_score(
                "recalibration", metric, arm, "static", outputs[arm].p, outputs["static"].p
            )
        arm_ece = metrics.SortedEvaluator(test.y, outputs[arm].p)
        gap = [static_ece.ece(c[test.day]) - arm_ece.ece(c[test.day]) for c in day_counts]
        ci = stats.percentile_ci(np.array(gap))
        add_ece("recalibration", arm, "static", outputs[arm].p, outputs["static"].p, ci)
    table = pd.DataFrame(rows)
    # Holm within each family of daily tests. ECE has no daily test (NaN), and its weekly p-value
    # cannot go below 0.125 with four windows, so it is judged by its interval only.
    tested = table["p_daily_sign_flip"].notna()
    table.loc[tested, "p_holm"] = (
        table[tested]
        .groupby("family")["p_daily_sign_flip"]
        .transform(lambda s: stats.holm(s.to_numpy()))
    )
    return table


# --------------------------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------------------------
def run(db_path: Path, out_dir: Path, artifact_dir: Path | None, params: dict | None = None):
    started = time.time()
    log(f"Loading {db_path.name}")
    frame = load_mart(db_path)
    is_real = len(frame) == config.REAL_ROW_COUNT
    if out_dir.resolve() == (ROOT / "results").resolve() and not is_real:
        raise SystemExit("Refusing to write synthetic output to results/.")
    out_dir.mkdir(parents=True, exist_ok=True)

    log("Training LightGBM on Train")
    model, encoder, scores, n_holdout = fit_and_score(frame, params)
    log(f"Best iteration: {model.best_iteration}")

    cal_mask = (frame["split"] == "calibration").to_numpy()
    cal_score, cal_y = scores[cal_mask], frame["is_fraud"].to_numpy()[cal_mask].astype(int)
    calibrators = {
        "platt": PlattCalibrator().fit(cal_score, cal_y),
        "isotonic": IsotonicCalibrator().fit(cal_score, cal_y),
        "venn_abers": VennAbersCalibrator().fit(cal_score, cal_y),
    }
    cal, val, test = (
        make_part(frame, scores, s, calibrators) for s in ("calibration", "validation", "test")
    )
    # Monotone calibration keeps the score order, so conformal sets built on calibrated
    # probabilities only need quantiles fitted on the same Calibration rows.
    priority_conformal = {
        a: ConformalClassifier(a, mondrian=True).fit(cal.probs["venn_abers"], cal.y)
        for a in config.PRIORITY_ALPHAS
    }

    log("Tuning policies on Validation, then scoring Test once")
    actions, tuning, chosen, raw_threshold = run_policies(val, test, priority_conformal)
    day_counts = stats.block_bootstrap_counts(int(test.day.max()) + 1)
    headline, policy_weekly, frontier = policy_tables(actions, test, chosen, day_counts)

    log("Calibration metrics with day-block bootstrap")
    calibration, calibration_weekly, bins, samples = calibration_tables(test, day_counts)

    log("Conformal coverage, recalibration and drift")
    coverage = conformal_table(cal, val, test)
    bounds = {
        "test_start": float(test.dt.min()),
        "calibration_span": float(cal.dt.max() - cal.dt.min()),
    }
    primary_params = chosen[config.PRIMARY_BUDGET, PRIMARY]
    recalibration, arms, arm_actions = recalibration_tables(
        frame, scores, test, primary_params, bounds
    )
    adaptive_p = arms[f"adaptive_delay_{config.PRIMARY_DELAY_DAYS}d"].p
    importance = gain_importance(model)
    monitored = [f for f in importance["feature"] if f not in encoder.levels][:30]
    if "transaction_amt" not in monitored:
        monitored.append("transaction_amt")
    windows, details = drift_tables(frame, monitored, cal, val, test, coverage, adaptive_p)

    log("Paired tests")
    tests = paired_tests(actions, test, day_counts, samples, (arms, arm_actions))

    run_info = {
        "synthetic_data": not is_real,
        "n_rows": len(frame),
        "n_features": len(feature_columns(frame)),
        "n_train_fit_rows": int((frame["split"] == "train").sum()) - n_holdout,
        "n_train_early_stopping_rows": n_holdout,
        "best_iteration": model.best_iteration,
        "raw_threshold_tuned": raw_threshold,
        "test_days": int(test.day.max()) + 1,
        "bootstrap_reps": config.BOOTSTRAP_REPS,
        "bootstrap_block_days": config.BOOTSTRAP_BLOCK_DAYS,
        "seed": config.SEED,
        "versions": {
            name: version(name)
            for name in ("lightgbm", "venn-abers", "scikit-learn", "duckdb", "numpy", "pandas")
        },
    }
    tables = {
        "split_summary": load_split_summary(db_path),
        "calibration_comparison": calibration,
        "calibration_by_window": calibration_weekly,
        "reliability_bins": bins,
        "decision_policy_comparison": headline,
        "decision_policy_by_window": policy_weekly,
        "budget_frontier": frontier,
        "policy_tuning_validation": tuning,
        "conformal_coverage": coverage,
        "drift_monitoring_windows": windows,
        "feature_drift": details,
        "rolling_ece": rolling_ece(test, adaptive_p),
        "adaptive_recalibration": recalibration,
        "paired_tests": tests,
        "feature_importance": importance.head(50),
    }
    for name, table in tables.items():
        table.to_csv(
            out_dir / f"{name}.csv", index=False, float_format="%.10g", lineterminator="\n"
        )
    info_text = json.dumps(run_info, indent=2) + "\n"
    (out_dir / "run_info.json").write_text(info_text, encoding="utf-8", newline="\n")
    log("Charts and report (both read the CSVs just written)")
    plots.draw_all(out_dir)
    report.write_report(out_dir)

    if artifact_dir:
        log("Saving the serving bundle")
        multipliers = {b: chosen[b, PRIMARY].block_multiplier for b in config.HEADLINE_BUDGETS}
        ServingBundle(
            model=model,
            encoder=encoder,
            features=feature_columns(frame),
            calibrator=calibrators["venn_abers"],
            conformal=ConformalClassifier(config.PRIMARY_ALPHA, mondrian=True).fit(cal.raw, cal.y),
            policies=policy_settings(val.probs["venn_abers"], val.amount, val.week, multipliers),
            score_reference=np.quantile(cal.raw, np.linspace(0, 1, 1001)),
            synthetic=not is_real,
        ).save(artifact_dir)
    log(f"Done in {time.time() - started:.0f} s")
    return tables


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, default=ROOT / "data/processed/shiftguard.duckdb")
    parser.add_argument("--out", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    is_default = args.out.resolve() == (ROOT / "results").resolve()
    run(args.db, args.out, ROOT / "artifacts" / "full" if is_default else None)


if __name__ == "__main__":
    main()
