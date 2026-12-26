# Power BI dashboard

![Executive summary page in Power BI Desktop](images/executive_summary.png)

A 3-page executive report on the ShiftGuard results. The data is the five CSV
files in [`results/bi_marts/`](../results/bi_marts/), written by `scripts/export_bi_marts.py` from
the real IEEE-CIS run.

**Status:** built and run in Power BI Desktop 2.161 (December 2026). All 22 measures were compared
with the published CSVs in `results/` and match them.

**To open it:** open `ShiftGuard.pbip` in Power BI Desktop, choose **Transform data > Edit
parameters**, set `MartFolder` to the full path of your `results/bi_marts` folder ending with a path
separator, then apply the change and refresh. The project ships without data, so visuals are blank
until then. If you save it, do not commit your own folder path.

The rest of this page explains how it is built, so it can also be recreated by hand.

Money values are USD under the assumed cost matrix in [`docs/SPEC.md`](../docs/SPEC.md), not
measured business savings.

## 1. Star schema

```mermaid
erDiagram
    dim_time_window ||--o{ fact_window_performance : window_key
    dim_time_window ||--o{ fact_drift_telemetry : window_key
    dim_policy_strategy ||--o{ fact_window_performance : strategy_key
    dim_policy_strategy ||--o{ fact_budget_frontier : strategy_key
```

| Table | One row per | Used for |
|---|---|---|
| `dim_time_window` | evaluation window (validation, then test weeks) | time axis, partial-week flag |
| `dim_policy_strategy` | decision strategy | names, probability source, review yes/no |
| `fact_window_performance` | test week x strategy x budget (2%, 5%, 10%) | weekly cost and action mix |
| `fact_drift_telemetry` | window x monitored object x metric | PSI, KS, ECE, coverage, interval width |
| `fact_budget_frontier` | strategy x budget (0% to 20%), whole test period | cost against analyst capacity |

All relationships are one-to-many with single-direction filtering (dimension filters fact).
`fact_budget_frontier` has no window key because it covers the whole test period.

## 2. Power Query steps

1. **Home > Transform data > Manage Parameters > New.** Name `MartFolder`, type Text, value = the
   full path of your `results/bi_marts` folder, ending with a path separator.
2. **New Source > Blank Query > Advanced Editor.** Paste the query below, then repeat for each
   table, changing the file name and the query name.

```m
let
    Source = Csv.Document(
        File.Contents(MartFolder & "fact_window_performance.csv"),
        [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]
    ),
    Headers = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(
        Headers,
        List.Transform(Table.ColumnNames(Headers), each {_, type number}),
        "en-US"
    )
in
    Typed
```

3. `fact_window_performance` and `fact_budget_frontier` are fully numeric, so the query works as
   shown. For the other three tables, replace the `Typed` step:

```m
// fact_drift_telemetry
Typed = Table.TransformColumnTypes(Headers, {
    {"window_key", Int64.Type}, {"entity_type", type text}, {"entity", type text},
    {"metric", type text}, {"value", type number}}, "en-US")

// dim_time_window
Typed = Table.TransformColumnTypes(Headers, {
    {"window_key", Int64.Type}, {"window", type text}, {"transactions", Int64.Type},
    {"fraud_transactions", Int64.Type}, {"fraud_rate", type number},
    {"days_covered", type number}, {"partial_week", type logical}, {"split", type text},
    {"window_label", type text}, {"start_transaction_dt", Int64.Type}}, "en-US")

// dim_policy_strategy
Typed = Table.TransformColumnTypes(Headers, {
    {"strategy_key", Int64.Type}, {"strategy", type text}, {"strategy_label", type text},
    {"probability_source", type text}, {"block_rule", type text},
    {"uses_analyst_review", type logical}, {"is_primary", type logical},
    {"is_primary_comparator", type logical}}, "en-US")
```

4. **Close & Apply**, then create the four relationships in Model view.
5. Select `dim_time_window[window_label]` and set **Sort by column** to `window_key`.

The `"en-US"` locale matters: it makes decimal points parse correctly on any machine.

## 3. DAX measures

Create a blank table called `Key Measures` and paste these in. Do not call it `Measures`: with that
name, Power BI Desktop 2.161 hung while opening the project.

### Cost

```dax
Total Cost = SUM ( fact_window_performance[total_cost] )

Net Savings = SUM ( fact_window_performance[net_savings_vs_approve_all] )

Approve-All Loss = [Total Cost] + [Net Savings]

Savings % of Fraud Loss = DIVIDE ( [Net Savings], [Approve-All Loss] )

Transactions = SUM ( fact_window_performance[transactions] )

Cost per 1,000 Transactions = 1000 * DIVIDE ( [Total Cost], [Transactions] )
```

These add up over weeks only when **one strategy and one budget** are selected, so set both
slicers to single select.

### Primary comparison

```dax
Primary Cost =
CALCULATE (
    [Total Cost],
    REMOVEFILTERS ( dim_policy_strategy ),
    dim_policy_strategy[is_primary] = TRUE ()
)

Comparator Cost =
CALCULATE (
    [Total Cost],
    REMOVEFILTERS ( dim_policy_strategy ),
    dim_policy_strategy[is_primary_comparator] = TRUE ()
)

Venn-Abers Saving vs Uncalibrated = [Comparator Cost] - [Primary Cost]
```

### Action mix (weighted by transactions, so weeks combine correctly)

```dax
Escalation Rate =
DIVIDE (
    SUMX (
        fact_window_performance,
        fact_window_performance[escalate_rate] * fact_window_performance[transactions]
    ),
    [Transactions]
)

Block Rate =
DIVIDE (
    SUMX (
        fact_window_performance,
        fact_window_performance[block_rate] * fact_window_performance[transactions]
    ),
    [Transactions]
)

Budget Used % =
DIVIDE ( [Escalation Rate], SELECTEDVALUE ( fact_window_performance[budget] ) )
```

### Drift

```dax
Max Feature PSI =
CALCULATE (
    MAX ( fact_drift_telemetry[value] ),
    fact_drift_telemetry[entity_type] = "feature",
    fact_drift_telemetry[metric] = "psi"
)

Features Above PSI 0.2 =
CALCULATE (
    DISTINCTCOUNT ( fact_drift_telemetry[entity] ),
    fact_drift_telemetry[entity_type] = "feature",
    fact_drift_telemetry[metric] = "psi",
    fact_drift_telemetry[value] > 0.2
)

Score PSI =
CALCULATE (
    MAX ( fact_drift_telemetry[value] ),
    fact_drift_telemetry[entity_type] = "score",
    fact_drift_telemetry[metric] = "psi"
)

ECE =
CALCULATE (
    AVERAGE ( fact_drift_telemetry[value] ),
    fact_drift_telemetry[entity_type] = "calibration"
)

Fraud Coverage (Class-Conditional) =
CALCULATE (
    AVERAGE ( fact_drift_telemetry[value] ),
    fact_drift_telemetry[entity_type] = "conformal",
    fact_drift_telemetry[entity] = "mondrian_fraud"
)

Drift Status =
SWITCH (
    TRUE (),
    [Score PSI] > 0.2, "Score shift: review the model",
    [Max Feature PSI] > 0.2, "Feature shift: watch",
    "Stable"
)
```

`ECE` averages only within the current filter. Always put `fact_drift_telemetry[entity]` (the
calibration method) on the legend, so different methods are never averaged together.

### Budget frontier

```dax
Frontier Cost per 1,000 = AVERAGE ( fact_budget_frontier[cost_per_1000_txns] )

Frontier Net Savings = SUM ( fact_budget_frontier[net_savings_vs_approve_all] )

Savings CI Low = SUM ( fact_budget_frontier[net_savings_ci_low] )

Savings CI High = SUM ( fact_budget_frontier[net_savings_ci_high] )
```

The interval columns are filled only for the 2%, 5% and 10% budgets.

## 4. Page layout (16:9)

### Page 1: Executive summary
- **Slicers (top row, single select):** `dim_policy_strategy[strategy_label]`, default
  "Venn-Abers + VoR"; `fact_window_performance[budget]`, default 5%.
- **Cards:** Net Savings, Savings % of Fraud Loss, Cost per 1,000 Transactions, Budget Used %.
- **Bar chart:** `strategy_label` by Frontier Net Savings, filtered to a 5% budget, with Savings CI
  Low and High as error bars. Turn off the interaction with the strategy slicer.
- **Card with a text box:** Venn-Abers Saving vs Uncalibrated. Text: "Pre-declared primary
  comparison. The 95% interval includes zero: no clear difference."
- **Footer:** "Assumed cost matrix. Offline replay of historical data, not live savings."

### Page 2: Analyst capacity
- **Line chart:** `fact_budget_frontier[budget]` by Frontier Cost per 1,000, one line each for
  Uncalibrated, Platt and Venn-Abers with VoR, plus the tuned threshold as a dashed line.
- **Stacked column:** `window_label` by missed fraud loss, false block cost and review cost.
- **Table:** `window_label` by Escalation Rate, Block Rate and Total Cost. Mark partial weeks using
  `dim_time_window[partial_week]`.
- **Slicers:** the same two as page 1, kept in sync. Without them, the weekly visuals would add up
  every strategy and budget. Turn off the strategy slicer's effect on the line chart.

![Analyst capacity page](images/analyst_capacity.png)

### Page 3: Drift and calibration health
- **Cards:** Drift Status, Max Feature PSI, Features Above PSI 0.2, Score PSI.
- **Line chart:** `window_label` by ECE, legend `fact_drift_telemetry[entity]`.
- **Heatmap matrix:** `fact_drift_telemetry[entity]` by `window_label`, value Max Feature PSI, with a
  single-hue colour scale (white to blue).
- **Line chart:** `window_label` by Fraud Coverage (Class-Conditional), with a constant line at 0.90.

![Drift and calibration page](images/drift_and_calibration.png)

## 5. Checks after building

With "Venn-Abers + VoR" and a 5% budget selected, Total Cost and Net Savings must match the
`venn_abers_vor`, 5% row of
[`results/decision_policy_comparison.csv`](../results/decision_policy_comparison.csv) to the
nearest dollar.
