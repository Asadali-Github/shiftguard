# ShiftGuard

**Which card transactions should be approved, blocked, or sent to a human analyst, when there are only enough analysts to check 5% of them?**

[![CI](https://github.com/Asadali-Github/shiftguard/actions/workflows/ci.yml/badge.svg)](https://github.com/Asadali-Github/shiftguard/actions/workflows/ci.yml)

ShiftGuard is an end-to-end fraud decision system built on 590,540 real card transactions (IEEE-CIS): a dbt and DuckDB feature layer with leakage tests, a calibrated LightGBM model, a cost-aware review policy, drift monitoring, and a FastAPI service in Docker.

[Results report](results/summary_report.md) · [Model card](docs/MODEL_CARD.md) · [Specification](docs/SPEC.md) · [Power BI dashboard](bi/POWERBI_DASHBOARD_SPEC.md)

## What I found

Tested on the last 27 days of data, which the model, calibration and policy tuning never saw. I wrote down the analysis plan before the first test run, and changed no method after it.

- **The decision policy is what saves money.** With analysts checking the 5% of cases where a check is worth the most, the policy cost **$99,640 less** than one tuned score cut-off with no reviews (95% CI $79,148 to $121,266). Of that, $39,719 came from letting the blocking rule depend on the amount, and $59,921 from the reviews. Overall it removed **64.1%** of the loss from approving everything.
- **Fancier calibration did not help.** My main planned comparison was Venn-Abers calibration against the raw model scores, under the same policy. The result was a tie: a **-$175** difference (95% CI -$3,989 to $3,271, p = 0.9218). I fixed this comparison before seeing any test result, so it is reported as it came out.
- **A "90% coverage" guarantee can hide the cases that matter.** Standard conformal prediction covered 89.7% of all transactions but only **9.4%** of fraud. A class-conditional version covered 86.4% of fraud, still short of 90%.

Money values use an assumed cost matrix (below), so they compare strategies and are not real savings.

![Net saving by strategy at a 5% review budget](results/policy_savings.png)

## How it works

```mermaid
flowchart LR
    A[IEEE-CIS CSVs] --> B[dbt + DuckDB<br/>past-only features<br/>leakage tests]
    B --> C[LightGBM<br/>Train, 55% of time]
    C --> D[Calibration + conformal<br/>next 15%]
    D --> E[Tune review policy<br/>next 15%]
    E --> F[Evaluate by week<br/>last 15%]
    F --> G[Results, charts,<br/>Power BI tables]
    E --> H[FastAPI + Docker]
    H --> I[Decision log +<br/>live drift check]
```

For each transaction, the policy works out the expected cost of approving and of blocking, and picks the cheaper one. It then ranks cases by how much a review is expected to save (the **Value of Review**, or VoR) and sends the top ones to analysts, never going over the weekly budget.

| Decision | If it was fraud | If it was legitimate |
|---|---|---|
| Approve | lose the full amount | $0 |
| Block | $0 | $15 + 2% of the amount |
| Send to analyst | $8 | $8 |

## Results

### Net saving compared with approving everything

<!-- BEGIN:policy -->
| Strategy | 2% budget | 5% budget | 10% budget |
| --- | ---: | ---: | ---: |
| Raw score > 0.5 | $76,374 | $76,374 | $76,374 |
| Raw score, tuned threshold | $163,020 | $163,020 | $163,020 |
| Uncalibrated + VoR | $233,868 | $262,835 | $268,812 |
| Platt + VoR | $240,325 | $263,324 | $272,685 |
| Isotonic + VoR | $239,836 | $262,631 | $270,596 |
| Venn-Abers + VoR | $241,538 | $262,660 | $271,434 |
| Venn-Abers + VoR, uncertain first | $239,308 | $262,747 | $271,882 |
<!-- END:policy -->

Approving everything costs $409,594 over the test period. The four "+ VoR" calibration options are within noise of each other at a 5% budget.

![Cost against analyst capacity](results/budget_frontier.png)

Most of the gain arrives by a 5% to 6% budget. After that, few remaining cases are worth an $8 check.

### Venn-Abers policy against the alternatives, 5% budget

<!-- BEGIN:paired -->
| Compared with | Venn-Abers cheaper by | 95% CI | Weeks cheaper | Daily p | Holm p | Exact weekly p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncalibrated + VoR (primary) | -$175 | -$3,989 to $3,271 | 1 of 4 | 0.9218 | 0.9218 | 1.0000 |
| Platt + VoR | -$664 | -$2,604 to $1,287 | 1 of 4 | 0.5594 | 1.0000 | 0.7500 |
| Isotonic + VoR | $30 | -$1,619 to $1,848 | 3 of 4 | 0.9728 | 1.0000 | 1.0000 |
| Raw score, tuned threshold | $99,640 | $79,148 to $121,266 | 4 of 4 | <0.0001 | 0.0003 | 0.1250 |
| Approve all | $262,660 | $209,315 to $313,482 | 4 of 4 | <0.0001 | 0.0003 | 0.1250 |
<!-- END:paired -->

With only four weekly windows, the exact weekly p-value cannot go below 0.125. The daily test and the intervals carry the evidence.

### Calibration on the test period

<!-- BEGIN:calibration -->
| Method | Brier | Log-loss | ECE | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncalibrated | 0.02360 | 0.09835 | 0.00710 | 0.4917 | 0.8924 |
| Platt | 0.02377 | 0.09745 | 0.00480 | 0.4917 | 0.8924 |
| Isotonic | 0.02375 | 0.09749 | 0.00505 | 0.4770 | 0.8919 |
| Venn-Abers | 0.02374 | 0.09717 | 0.00510 | 0.4788 | 0.8920 |
<!-- END:calibration -->

ECE is the average gap between predicted and actual fraud rates. No calibration method beat the raw scores clearly on Brier, log-loss or ECE.

### Drift, week by week

<!-- BEGIN:drift -->
| Window | Transactions | Fraud rate | Max feature PSI | Score PSI | ECE raw | ECE Venn-Abers | ECE weekly refit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 75,560 | 3.46% | 0.271 | 0.0016 | 0.00939 | 0.00313 | n/a |
| Test week 0 | 19,680 | 2.72% | 0.247 | 0.0006 | 0.00624 | 0.01038 | 0.01089 |
| Test week 1 | 21,074 | 3.53% | 0.305 | 0.0016 | 0.00842 | 0.00664 | 0.00568 |
| Test week 2 | 19,812 | 3.69% | 0.335 | 0.0112 | 0.00831 | 0.00613 | 0.00500 |
| Test week 3 (partial, 6.3 days) | 16,289 | 4.11% | 0.368 | 0.0008 | 0.01184 | 0.00369 | 0.00591 |
<!-- END:drift -->

PSI measures how far a distribution has moved, and above 0.2 is usually called a major shift. Two running-maximum features passed 0.2, but the model's scores barely moved. This period is a mild test of drift, not a severe one.

![Conformal coverage by class](results/conformal_coverage.png)

## Power BI dashboard

![Power BI Desktop dashboard: net saving, share of fraud loss removed and strategy comparison](bi/images/executive_summary.png)

A three-page report built in Power BI Desktop from the real test results. The other pages cover analyst capacity and weekly drift. The project file and formulas are in [`bi/`](bi/POWERBI_DASHBOARD_SPEC.md).

## Quickstart

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.12 for you.

### 1. Check it works (no Kaggle account needed)

This uses a small **synthetic** dataset and model, only to prove the code runs. Every scoring response is marked `"synthetic_model": true`.

```bash
git clone https://github.com/Asadali-Github/shiftguard.git
cd shiftguard
uv sync
uv run dbt build --project-dir dbt_shiftguard --profiles-dir dbt_shiftguard --target ci
uv run pytest
```

Start the API with Docker (on Windows PowerShell, type `curl.exe` instead of `curl`):

```bash
docker compose up --build --detach --wait
curl -H "Content-Type: application/json" --data @artifacts/demo/example_request.json http://127.0.0.1:8000/score
docker compose down
```

Interactive API docs are at `http://127.0.0.1:8000/docs` while it is running.

Measured on my Windows laptop from a fresh clone, with packages and the Docker base image already downloaded:

| Step | Time | Expected result |
|---|---:|---|
| dbt build | 7 s | 39 of 39 passed (6 models, 33 tests) |
| pytest | 25 to 45 s | 103 passed |
| Docker build and start | 21 s | container reports healthy |

The first run takes longer because it has to download the packages.

### 2. Reproduce the real results

1. Accept the [competition rules](https://www.kaggle.com/competitions/ieee-fraud-detection/rules) on Kaggle. The data cannot be redistributed, so it is not in this repository.
2. Create the folder `data/raw/` and put `train_transaction.csv` and `train_identity.csv` in it.
3. Run:

```bash
uv run dbt build --project-dir dbt_shiftguard --profiles-dir dbt_shiftguard --target full
uv run python scripts/run_experiment.py
uv run python scripts/export_bi_marts.py
```

This rewrites everything in `results/`. Seeds are fixed, and repeated runs on my machine gave identical numbers. A different operating system or CPU may change the last digits.

## API

| Endpoint | What it does |
|---|---|
| `GET /health` | Status, and whether the demo model is loaded |
| `POST /score` | One decision, with probability, interval and expected value of a review |
| `POST /score/batch` | Up to 1,000 decisions, with a hard cap on reviews |
| `GET /drift/summary` | Weekly test results, plus live statistics from the decision log |

`POST /score` cannot rank a transaction against a week it has not seen yet, so it uses a cut-off learned from past weeks. Only the batch endpoint enforces the budget exactly.

## How leakage is prevented

- Every rolling feature ends one second before the transaction (`RANGE ... AND 1 PRECEDING`), so it cannot see itself, same-second transactions, or the future.
- A dbt test rebuilds those features a second way and compares them. Another test adds future rows and checks that no past feature changes.
- Fraud labels are never used in a feature. The four time periods never overlap.
- The analysis plan was committed before the first test-set run ([section i](docs/SPEC.md)).

## Limitations

- One dataset, one 27-day test period, and one model fit. The intervals do not cover retraining variation.
- The cost matrix is assumed, and analysts are assumed to be always right.
- This replays past data. In production, blocking a payment changes which labels you ever get to see.
- Card and customer identities are approximations, because the dataset has no customer ID.

More detail is in the [model card](docs/MODEL_CARD.md).

## Repository layout

```
dbt_shiftguard/   SQL features and leakage tests
src/shiftguard/   calibration, conformal, policy, drift and statistics
scripts/          experiment, Power BI export, demo bundle, docs sync
api/              FastAPI service
tests/            pytest suite and the synthetic fixture
results/          real result tables and charts
bi/               Power BI project, screenshots and build guide
docs/             model card, specification
```

Built by Asad Ali with Python, dbt, DuckDB, LightGBM, FastAPI and Docker. No paid LLM or API calls. Code is under the [MIT licence](LICENSE).
