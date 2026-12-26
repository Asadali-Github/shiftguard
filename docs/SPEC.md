# ShiftGuard — System Specification

Status: v1.0.0. This document is the contract every later milestone is checked against.
If code and this spec disagree, the code is wrong until the spec is deliberately amended.

---

## (a) System overview

**ShiftGuard** is a drift-resilient, calibrated risk-decisioning system for card fraud under
**temporal distribution shift**. It answers one operational question per transaction:

> Given a fixed analyst capacity, should this transaction be **AUTO_APPROVE**, **AUTO_BLOCK**,
> or **ESCALATE_TO_ANALYST**, so that expected business loss is minimised — and does that
> policy stay sound as the data drifts week by week?

| Layer | Technology | Responsibility |
|---|---|---|
| Storage & transforms | DuckDB + dbt (`dbt-duckdb`) | Raw ingestion, typed staging, chronological split, leak-free window features |
| Scoring model | LightGBM | Raw fraud score `s(x)` trained on the Train split only |
| Probability calibration | Venn-Abers (primary), Platt, Isotonic (comparators) | Map `s(x)` to calibrated `p(x) = P(y=1 \| x)`; Venn-Abers also gives an interval `[p0, p1]` |
| Uncertainty | Split / class-conditional (Mondrian) Conformal Prediction (own implementation, checked against MAPIE) | Prediction sets `{0}`, `{1}`, `{0,1}` with finite-sample coverage guarantee under exchangeability |
| Decision policy | `src/shiftguard` | Expected-loss minimisation + Value-of-Review ranking under a review budget |
| Serving | FastAPI + Uvicorn, Docker | `GET /health`, `POST /score`, `POST /score/batch`, `GET /drift/summary`, decision telemetry to DuckDB |
| Reporting | Power BI (`bi/`, `results/bi_marts/`), matplotlib (`results/`) | Star-schema BI marts, DAX spec, weekly drift, calibration, cost and budget-frontier charts |

Core idea: a model that ranks well (high AUC) can still make **expensive decisions** if its
probabilities are miscalibrated, and calibration fitted on old data decays under drift.
ShiftGuard measures that decay explicitly, in money, on out-of-time weekly windows.

---

## (b) Data provenance — IEEE-CIS Fraud Detection

- **Source:** Kaggle competition *IEEE-CIS Fraud Detection* (`ieee-fraud-detection`), data
  provided by Vesta Corporation in partnership with the IEEE Computational Intelligence Society.
- **Files used:**
  - `train_transaction.csv` — one row per transaction; contains `TransactionID`, `isFraud`,
    `TransactionDT`, `TransactionAmt`, `ProductCD`, `card1-6`, `addr1-2`, `dist1-2`,
    `P_emaildomain`, `R_emaildomain`, `C1-14`, `D1-15`, `M1-9`, `V1-339`.
  - `train_identity.csv` — device/network identity attributes (`id_01-38`, `DeviceType`,
    `DeviceInfo`) for a subset of transactions.
- **Join:** `train_transaction` **LEFT JOIN** `train_identity` **ON `TransactionID`**.
  Left join because not every transaction has an identity record; missing identity is itself
  information and is kept as NULL (never imputed from other rows).
- **Not used:** `test_transaction.csv` / `test_identity.csv` (no labels) — all evaluation is
  on held-out, labelled, later-in-time slices of the train files.
- **Time:** `TransactionDT` is a timedelta in **seconds** from an undisclosed reference
  datetime. It is the only clock in the system. No calendar dates are inferred.
- **Amount:** `TransactionAmt` is treated as USD for the cost model (the dataset does not state
  a currency; this assumption is documented, not hidden).
- **Label caveat:** per the data provider's description, once a card/account is confirmed as
  fraud, later linked transactions may also be labelled fraud. This makes entity-level
  features powerful and is exactly why the leak-free contract in (d) is strict.
- **Licensing:** competition data may not be redistributed. Raw and processed data are
  `.gitignore`d; users download with their own Kaggle credentials. Row counts, fraud rate and
  `TransactionDT` range are **measured and recorded at M1**, never quoted from memory.

---

## (c) Chronological 4-way split on `TransactionDT`

Strictly time-ordered, strictly non-overlapping, **zero shuffling**, no row appears in two
splits, no random sampling anywhere in the split logic.

Definitions (computed once over the joined training table, stored in a dbt model):

```
t_min = min(TransactionDT)
t_max = max(TransactionDT)
span  = t_max - t_min
```

| Split | Interval on `TransactionDT` | Sole permitted use |
|---|---|---|
| **Train** | `[t_min, t_min + 0.55*span)` | Fit LightGBM (and train-only encoders). Early stopping uses the **last 10% of Train by time** as an internal holdout — never Calibration. |
| **Calibration** | `[t_min + 0.55*span, t_min + 0.70*span)` | **Exclusively** fit Venn-Abers, Platt, Isotonic and conformal nonconformity quantiles. |
| **OOT Validation / Threshold Tuning** | `[t_min + 0.70*span, t_min + 0.85*span)` | **Exclusively** tune cost/budget policy parameters (e.g. conformal `alpha`, tie-breaks). No model or calibrator refitting. |
| **OOT Drift Test** | `[t_min + 0.85*span, t_max]` (closed at `t_max`) | Final, touched-once evaluation, sliced into weekly windows. |

**Weekly windows (Drift Test only):**

```
t_test = t_min + 0.85*span
week_k = [t_test + 604800*k, t_test + 604800*(k+1)),   k = 0, 1, 2, ...
```

The final window is truncated at `t_max` (inclusive). Its row count is reported; if it is a
partial week this is flagged in every table and chart rather than silently merged.

**Invariants (tested):**
1. Every row is in exactly one split; split row counts sum to the joined table count.
2. `max(TransactionDT)` of each split `<` `min(TransactionDT)` of the next split.
3. No fitted object (model, calibrator, conformal quantile, policy) has seen rows from a
   later split than its permitted one.

---

## (d) Leak-free feature engineering contract

**Rule:** a feature for transaction *i* may only use information with
`TransactionDT < TransactionDT_i` (strictly earlier), plus the raw attributes of row *i*
itself that are known at authorisation time. `isFraud` is **never** an input to any feature.

**Entities.** IEEE-CIS has no customer ID. ShiftGuard uses documented proxies:
- `card_key = card1 || card2 || card3 || card5`
- `cust_key = card1 || addr1 || P_emaildomain` (customer proxy)

**Velocity features** are computed in dbt with DuckDB window functions using a
`RANGE` frame that **ends at `1 PRECEDING`**, so the current row and any same-second rows are
excluded (`TransactionDT` is integer seconds):

```sql
count(*) over (
    partition by card_key
    order by TransactionDT
    range between 86400 preceding and 1 preceding
) as card_txn_count_24h,

avg(TransactionAmt) over (
    partition by cust_key
    order by TransactionDT
    range between 604800 preceding and 1 preceding
) as cust_amt_mean_7d,

count(*) over (
    partition by cust_key
    order by TransactionDT
    range between unbounded preceding and 1 preceding
) as cust_txn_count_expanding
```

Planned windows: 1 h (3600 s), 24 h (86400 s), 7 d (604800 s), expanding. Derived ratios
(e.g. `TransactionAmt / cust_amt_mean_7d`) use only these past-only aggregates.

**Prohibited:**
- Any `FOLLOWING` frame, `CURRENT ROW` frame end, `lead()`, or full-partition aggregate
  without an ordering frame.
- Target encoding or any statistic of `isFraud` (including "past fraud count") — the label
  is not reliably known at authorisation time.
- Global statistics (frequency encodings, means, scalers) computed over more than the Train
  split. Such encoders are fitted on Train and applied unchanged to later splits.
- Using `TransactionID` order as a proxy for time.

**Verification:** a leakage test recomputes features on a synthetic fixture after
appending future rows and asserts every earlier row's features are byte-identical.

---

## (e) Retail card fraud cost matrix and decision policy

### Costs per transaction *i* (amount `A_i = TransactionAmt_i`, label `y_i`)

| Action | `y_i = 1` (fraud) | `y_i = 0` (legitimate) |
|---|---|---|
| `AUTO_APPROVE` | **FN:** `A_i` (full loss) | 0 |
| `AUTO_BLOCK` | 0 | **FP:** `15.0 + 0.02 * A_i` (customer churn friction + lost interchange) |
| `ESCALATE_TO_ANALYST` | `8.0` | `8.0` |

Modelling assumption: an analyst review costs a fixed **8.0 USD** and resolves the
transaction correctly (fraud blocked, legitimate approved). Analyst error is out of scope for
v0.1 and stated as a limitation.

### Expected loss given calibrated probability `p_i`

```
EL_approve(i)  = p_i * A_i
EL_block(i)    = (1 - p_i) * (15.0 + 0.02 * A_i)
EL_escalate(i) = 8.0
```

Without review, the Bayes-optimal automatic action is `argmin(EL_approve, EL_block)`, i.e.
block iff

```
p_i > p*(A_i) = (15.0 + 0.02 * A_i) / (15.0 + 1.02 * A_i)
```

The threshold is **amount-dependent**: large transactions are blocked at lower probabilities.
This is only correct if `p_i` is calibrated — the reason calibration is in the pipeline.

### Value of Review (VoR) and budgeted escalation

```
EL_auto(i) = min(EL_approve(i), EL_block(i))
VoR(i)     = EL_auto(i) - 8.0
```

`VoR(i)` is the expected money saved by sending transaction *i* to an analyst instead of
deciding automatically.

**Policy, per weekly window `w` with `N_w` transactions and budget fraction `b`:**
1. Capacity `K_w = floor(b * N_w)`.
2. Rank transactions by `VoR(i)` descending.
3. Escalate the top `K_w` transactions **with `VoR(i) > 0`** (never pay for a review that is
   not expected to pay back; unused capacity is reported).
4. All others receive `argmin(EL_approve, EL_block)`.

Budgets: **b ∈ {0.02, 0.05, 0.10}** as headline operating points, plus a **frontier sweep
b ∈ [0.00, 0.20]** (step 0.01) showing realised cost vs. analyst capacity.

Venn-Abers / conformal variant (compared, not assumed better): transactions whose conformal
set is `{0,1}` or whose Venn-Abers interval `[p0, p1]` straddles `p*(A_i)` are given escalation
priority ahead of VoR ties.

### Realised cost (what is reported)

```
Cost_w = Σ_i [ 1{a_i=APPROVE} * y_i * A_i
             + 1{a_i=BLOCK}   * (1 - y_i) * (15.0 + 0.02 * A_i)
             + 1{a_i=ESCALATE} * 8.0 ]
```

Reported per window and in total, also normalised per 1,000 transactions.

### Baselines (same windows, same cost function)

| Baseline | Definition |
|---|---|
| **Approve-All** | `a_i = APPROVE` for all *i*. `Cost = Σ y_i * A_i`. |
| **Uncalibrated Threshold** | Raw LightGBM score `s_i` treated as a probability; block iff `s_i > 0.5`, else approve; no review. |
| **Uncalibrated + policy** | Raw `s_i` plugged into the full EL/VoR policy above (isolates the value of calibration). |
| **Platt / Isotonic + policy** | Same policy with alternative calibrators. |
| **Venn-Abers + policy** | ShiftGuard primary. |

Calibration is additionally reported with Brier score, log loss, ECE (equal-mass bins) and
reliability curves per window, to link calibration decay to cost decay.

---

## (f) Repository layout

```
ShiftGuard/
├── dbt_shiftguard/        dbt project: sources, staging, split assignment, leak-free velocity features, marts & tests
├── src/shiftguard/        Python package: data access, LightGBM training, Venn-Abers, conformal, cost policy & drift
├── api/                   FastAPI service (`main.py`), schemas, telemetry writer
├── scripts/               CLI entry points (seed CI fixture, train/evaluate, export BI marts)
├── tests/                 pytest suite; synthetic fixtures live ONLY here
├── bi/                    `ShiftGuard.pbip` project, screenshots, `POWERBI_DASHBOARD_SPEC.md` (star schema, Power Query steps, DAX measures, 3-page layout)
├── docs/                  `SPEC.md` (this file), `MODEL_CARD.md`
├── results/               Committed, small, reproducible outputs (metrics CSVs, PNG charts, `bi_marts/*.csv`)
├── data/raw/              (gitignored) Kaggle CSVs (`train_transaction.csv`, `train_identity.csv`)
├── data/processed/        (gitignored) DuckDB database, Parquet
├── artifacts/             (model binaries gitignored; lightweight CI demo fixture allowed)
├── Dockerfile, docker-compose.yml, .github/workflows/ci.yml
├── pyproject.toml, uv.lock, LICENSE, README.md, .python-version
```

---

## (g) Non-negotiable operating rules

1. **Zero paid LLM calls.** No runtime, training or evaluation step calls a paid LLM API.
2. **Zero leakage.** Contracts (c) and (d) are enforced by tests, not by convention.
   A failing leakage test blocks the milestone.
3. **Zero invented numbers.** Every number in README, `results/`, dashboards or this spec's
   future revisions must be produced by a committed script on the real data, and be
   reproducible from it. No placeholder metrics, no "approximately" figures from memory.
4. **Synthetic data only where declared.** Synthetic fixtures exist only under `tests/`, and
   synthetic data may only reach the API or dashboards when `SHIFTGUARD_DEMO_MODE=1` is set
   explicitly; every demo-mode output is labelled as synthetic.
5. **Test set touched once.** OOT Drift Test is used for final evaluation only; no
   hyperparameter, threshold or calibrator is adjusted after looking at it.
6. **No secrets in git.** Kaggle credentials and `.env` files are never committed.
7. **Determinism.** Fixed random seeds for LightGBM; reruns reproduce the same metrics.

---

## (h) Milestones and verification gates

A milestone is complete only when **every** gate passes and the evidence is committed.

| # | Milestone | Verification gate |
|---|---|---|
| **M0** | Repo scaffold, spec & real data check | `pyproject.toml`, `uv.lock`, `LICENSE`, `.gitignore`, `.python-version`, `src/shiftguard/__init__.py`, `docs/SPEC.md` exist; `uv sync` succeeds on Python 3.12; `import shiftguard` returns `0.1.0`; `ruff check` clean; `data/raw/` verified before proceeding to M1. |
| **M1** | Analytics engineering (`dbt-duckdb` + leak-free marts) | `stg_transactions`, `stg_identity`, `int_entity_velocity_features` (strictly `RANGE BETWEEN ... PRECEDING AND 1 PRECEDING`), and `mart_model_features` build cleanly in DuckDB; dbt schema + singular chronology/leakage tests pass on both CI fixture and full IEEE-CIS data; split counts and time bounds recorded. |
| **M2** | Core ML, calibration, conformal abstention & drift | LightGBM trained on Train only (early stopping on internal trailing Train holdout); Venn-Abers, Platt, Isotonic, and Conformal quantiles fitted on Calibration only; cost/budget policy tuned on OOT Validation only; evaluated once on OOT Drift Test weekly windows for `b ∈ {2%, 5%, 10%}` + `0–20%` frontier, with bootstrap CIs, paired significance tests, PSI/KS/ECE/coverage drift monitoring, and adaptive recalibration lift exported to `results/*.csv` and `results/*.png`. |
| **M3** | Production FastAPI service, Docker & CI | `api/main.py` serves `GET /health`, `POST /score`, `POST /score/batch`, `GET /drift/summary` with DuckDB telemetry persistence and `SHIFTGUARD_DEMO_MODE=1`; `Dockerfile`, `docker-compose.yml`, and `.github/workflows/ci.yml` pass `ruff`, `pytest`, dbt smoke tests, and Docker build. |
| **M4** | Executive BI layer | `scripts/export_bi_marts.py` exports `<5 MB` Power BI star-schema tables to `results/bi_marts/` (`dim_time_window`, `dim_policy_strategy`, `fact_window_performance`, `fact_drift_telemetry`, `fact_budget_frontier`); `bi/POWERBI_DASHBOARD_SPEC.md` documents relationships, Power Query steps, DAX measures, and 3-page layout. |
| **M5** | Model card, executive README & freeze tag | `docs/MODEL_CARD.md` and `README.md` match `results/*.csv` verbatim with verified relative chart paths and cold-clone quickstart; `ruff`, `pytest`, and CI dbt build pass; annotated tag `v1.0-freeze` created. |
| **M6** | Pre-push security audit & GitHub publish | Clean `git status`, zero secrets/raw CSVs/`.duckdb`/files >10 MB in tracked files or full git history, zero hardcoded local home-directory paths, repo pushed to `Asadali-Github/shiftguard` with `v1.0-freeze` GitHub Release and topics. |
| **M7** | Independent post-push audit & cold-clone verification | All 6 audit areas pass (Security & Hygiene, Freeze & GitHub Metadata + green CI, README & Visual Rendering, Cross-Artifact Numerical Consistency, Cold-Clone Reproducibility, Remediation). |

---

## (i) Analysis plan, fixed before the first real M2 run

Added at M2 and committed before any model was scored on the real OOT Drift Test.

- **Primary comparison (one):** realised cost of Venn-Abers + VoR against Uncalibrated + VoR at
  the 5% review budget. Everything else is secondary and Holm-adjusted within its family.
- **Tuned on OOT Validation only:** a multiplier on the break-even block threshold
  (0.6, 0.8, 1.0, 1.25, 1.5, 2.0; ties go to 1.0), the conformal alpha of the uncertainty variant
  (0.05, 0.10, 0.20), and one fixed threshold for the no-review raw-score baseline. Every
  VoR strategy, including the uncalibrated one, gets the same search.
- **Uncertainty variant:** exact VoR ties almost never happen with real amounts, so "priority
  ahead of ties" is implemented as: rows with VoR > 0 whose Venn-Abers interval straddles the
  break-even point, or whose Mondrian conformal set is {0, 1}, are escalated first.
- **LightGBM:** fixed hyperparameters, no class re-weighting (that would make the uncalibrated
  baseline look artificially bad). Early stopping on the last 10% of Train by time; no refit.
- **Drift references:** Train for features, Calibration for scores. Monitored features are the
  30 numeric features with the highest gain, plus the transaction amount.
- **Delayed-label recalibration arm:** the only arm fitted on rows after Calibration. At the start
  of each test week, Venn-Abers is refitted on scores whose labels are at least 14 days old (7
  and 30 days as sensitivity), over a trailing window as long as the Calibration split. The
  model and the policy parameters stay frozen.
- **Uncertainty:** circular 3-day block bootstrap over test days (2,000 resamples) and paired
  sign-flip tests on daily totals. Exact weekly sign-flip p-values are also reported, but with
  four windows they cannot go below 0.125.
- **A difference is called clear** only if its 95% interval excludes zero and its Holm-adjusted
  daily p-value is below 0.05. ECE has no daily total, so it is judged on its interval only.
