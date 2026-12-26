# ShiftGuard model card

Version 1.0.0. All tables here are generated from `results/*.csv` by `scripts/sync_docs.py`.

## 1. Summary

| | |
|---|---|
| **Task** | Approve, block or escalate a card transaction under a fixed analyst budget |
| **Model** | LightGBM binary classifier, 466 features, 263 trees |
| **Calibration** | Inductive Venn-Abers (served), with Platt, isotonic and raw scores as comparisons |
| **Policy** | Expected-cost decision with Value-of-Review (VoR) ranking and a weekly review cap |
| **Data** | IEEE-CIS Fraud Detection, training files only |
| **Intended use** | Portfolio and research demonstration of calibrated, cost-aware decisions |
| **Not for** | Real payment decisions, credit decisions, or any automated action on a person |

## 2. Data

- **Source:** Kaggle competition *IEEE-CIS Fraud Detection*, provided by Vesta Corporation.
- **Size:** 590,540 transactions over 182 days; 144,233 have an identity record.
- **Clock:** seconds from an undisclosed start date, so no calendar dates are claimed.
- **Licence:** the data may not be redistributed. This repository holds only code, aggregate results
  and a synthetic fixture.
- **Labels:** the provider says later transactions linked to a confirmed fraud can also be labelled
  as fraud. Some labels are therefore about an account, not a single payment.

The split is by time, with no shuffling:

<!-- BEGIN:splits -->
| Split | Transactions | Fraud | Fraud rate | Days |
| --- | ---: | ---: | ---: | ---: |
| Train | 354,011 | 11,974 | 3.38% | 100.1 |
| Calibration | 84,114 | 3,390 | 4.03% | 27.3 |
| Validation | 75,560 | 2,617 | 3.46% | 27.3 |
| Test | 76,855 | 2,682 | 3.49% | 27.3 |
<!-- END:splits -->

| Period | The only thing it was used for |
|---|---|
| Train | Fitting LightGBM. The last 10% of its time span decides when to stop training. |
| Calibration | Fitting the calibrators and conformal quantiles |
| Validation | Choosing policy parameters |
| Test | The final evaluation. The delayed-label experiment in section 7 also learns from test labels, but only after they would have arrived. |

## 3. Features and leakage controls

- 24-hour, 7-day, 1-hour and all-history counts, sums and averages per card and per customer proxy.
- Every window ends at `1 PRECEDING`, one second before the transaction.
- Entities are approximations: `card_key` joins `card1`, `card2`, `card3`, `card5`; `cust_key` joins
  `card1`, `addr1` and the purchaser email domain. Rows with missing parts share an "NA" group.
- Text categories are encoded from Train only. Unseen values are treated as missing.
- The dataset's own anonymised columns (`C`, `D`, `M`, `V`) are used as given. How they were built is
  not public, so leakage inside them cannot be ruled out here.

## 4. Cost assumptions

| Decision | Fraud | Legitimate |
|---|---|---|
| Approve | full amount | $0 |
| Block | $0 | $15 + 2% of the amount |
| Escalate | $8 | $8 |

These numbers are assumptions, not Vesta's costs. Amounts are treated as US dollars, although the
dataset does not state a currency. Different costs would change every money figure and could change
the ranking of strategies. No sensitivity analysis on the cost matrix was run.

## 5. Results on the test period

### Policy: net saving against approving everything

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

Where the saving comes from, going one step at a time from the tuned single cut-off ($246,573):

1. Letting the block threshold depend on the amount, with no reviews: $206,854.
2. Adding reviews for the best 5% of cases: $146,934.

### Pre-declared comparison and paired tests (5% budget)

<!-- BEGIN:paired -->
| Compared with | Venn-Abers cheaper by | 95% CI | Weeks cheaper | Daily p | Holm p | Exact weekly p |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Uncalibrated + VoR (primary) | -$175 | -$3,989 to $3,271 | 1 of 4 | 0.9218 | 0.9218 | 1.0000 |
| Platt + VoR | -$664 | -$2,604 to $1,287 | 1 of 4 | 0.5594 | 1.0000 | 0.7500 |
| Isotonic + VoR | $30 | -$1,619 to $1,848 | 3 of 4 | 0.9728 | 1.0000 | 1.0000 |
| Raw score, tuned threshold | $99,640 | $79,148 to $121,266 | 4 of 4 | <0.0001 | 0.0003 | 0.1250 |
| Approve all | $262,660 | $209,315 to $313,482 | 4 of 4 | <0.0001 | 0.0003 | 0.1250 |
<!-- END:paired -->

**The primary comparison is a null result.** Venn-Abers did not lower cost compared with the raw
scores. At a 2% budget it was $7,669 cheaper, but that interval also includes zero (-$750 to
$16,053).

### Calibration

<!-- BEGIN:calibration -->
| Method | Brier | Log-loss | ECE | PR-AUC | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Uncalibrated | 0.02360 | 0.09835 | 0.00710 | 0.4917 | 0.8924 |
| Platt | 0.02377 | 0.09745 | 0.00480 | 0.4917 | 0.8924 |
| Isotonic | 0.02375 | 0.09749 | 0.00505 | 0.4770 | 0.8919 |
| Venn-Abers | 0.02374 | 0.09717 | 0.00510 | 0.4788 | 0.8920 |
<!-- END:calibration -->

The raw model was trained without class re-weighting, so it was already close to calibrated. That
left little for a calibrator to fix. Venn-Abers and isotonic also merge nearby scores into steps,
which costs a little PR-AUC.

![Reliability curves](../results/reliability_curves.png)

### Conformal coverage

<!-- BEGIN:conformal -->
| Method | Overall | Legitimate | Fraud | Sets with both labels |
| --- | ---: | ---: | ---: | ---: |
| Split, 95% target | 94.8% | 97.6% | 16.1% | 0.0% |
| Class-conditional, 95% target | 94.4% | 94.5% | 93.1% | 37.5% |
| Split, 90% target | 89.7% | 92.6% | 9.4% | 0.0% |
| Class-conditional, 90% target | 89.0% | 89.1% | 86.4% | 16.4% |
<!-- END:conformal -->

Split conformal reaches its overall target by getting the common class right and mostly missing
fraud. The class-conditional version fixes most of that, but it still falls short of its target on
fraud. Conformal guarantees assume past and future data are interchangeable, which is not true here.

## 6. Drift

<!-- BEGIN:drift -->
| Window | Transactions | Fraud rate | Max feature PSI | Score PSI | ECE raw | ECE Venn-Abers | ECE weekly refit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | 75,560 | 3.46% | 0.271 | 0.0016 | 0.00939 | 0.00313 | n/a |
| Test week 0 | 19,680 | 2.72% | 0.247 | 0.0006 | 0.00624 | 0.01038 | 0.01089 |
| Test week 1 | 21,074 | 3.53% | 0.305 | 0.0016 | 0.00842 | 0.00664 | 0.00568 |
| Test week 2 | 19,812 | 3.69% | 0.335 | 0.0112 | 0.00831 | 0.00613 | 0.00500 |
| Test week 3 (partial, 6.3 days) | 16,289 | 4.11% | 0.368 | 0.0008 | 0.01184 | 0.00369 | 0.00591 |
<!-- END:drift -->

- **Input drift:** two features passed PSI 0.2 in every window: the running maximum amount per card
  and per customer. Part of this is built in, because a maximum over all history can only grow.
- **Score drift:** very small (highest weekly score PSI 0.0112).
- **Calibration:** the worst Venn-Abers week was test week 0, when fraud fell to 2.72% after 4.03% in
  the calibration period. Raw scores were worst in week 3, when fraud rose to 4.11%.
- **Interval width:** the mean Venn-Abers width stayed near 0.0008 in every window, so it gave no
  useful warning of the calibration changes above.

![Feature drift](../results/feature_drift_heatmap.png)

## 7. Weekly recalibration with late labels

Venn-Abers is refitted at the start of each test week, using only labels old enough to have arrived.

<!-- BEGIN:recalibration -->
| Calibrator | Brier | Log-loss | ECE | Cost at 5% budget |
| --- | ---: | ---: | ---: | ---: |
| Static (never refitted) | 0.02374 | 0.09717 | 0.00510 | $146,934 |
| Weekly refit, labels 7 days late | 0.02375 | 0.09716 | 0.00256 | $145,121 |
| Weekly refit, labels 14 days late | 0.02383 | 0.09723 | 0.00374 | $148,281 |
| Weekly refit, labels 30 days late | 0.02374 | 0.09701 | 0.00487 | $146,405 |
<!-- END:recalibration -->

No refit schedule clearly lowered cost, Brier or log-loss. The 14-day version improved overall ECE,
with an interval that excludes zero. That is one of several unadjusted ECE checks, the 7-day and
30-day versions did not show it clearly, and ECE got worse in two of the four weeks.

## 8. How uncertainty was measured

- **Intervals:** circular block bootstrap over days (3-day blocks, 2,000 resamples).
- **Tests:** paired sign-flip on daily totals, with Holm adjustment inside each family.
- **Weekly tests:** exact, but with four windows they cannot go below p = 0.125.
- **"Clear difference"** means the interval excludes zero and the adjusted p is below 0.05.

## 9. Limitations

- **One period, one fit.** 27 test days and a single trained model. The intervals leave out
  variation from retraining, other seeds and other periods.
- **Perfect analysts.** Reviews are assumed to be always right and to cost the same every time.
- **Weekly ranking uses the whole week.** The offline policy ranks a full week at once. A live system
  sees transactions one by one, so `/score` uses a cut-off learned on validation. The cost of that
  difference was not measured.
- **Label delay.** Real fraud reports arrive at varying times, not after a fixed number of days.
- **No feedback loop.** Blocking a payment hides whether it was really fraud. This replay always
  knows the truth, and a live system would not.
- **No fairness assessment.** The data has no personal attributes to test against. Email domain,
  location code and device can still stand in for them.

## 10. Serving

The API serves the Venn-Abers version. Given the null result, raw scores would be a reasonable and
simpler choice; Venn-Abers is kept because it also returns a probability interval.
`SHIFTGUARD_DEMO_MODE=1` loads a tiny model trained on synthetic data, for checking that the service
runs. Its decisions mean nothing about real fraud, and every response says so.
