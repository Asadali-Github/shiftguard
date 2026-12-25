-- Measured row counts, fraud rate and time bounds per split (quoted in the docs, never typed by hand).
select
    split,
    count(*) as n_rows,
    sum(is_fraud) as n_fraud,
    avg(is_fraud) as fraud_rate,
    min(transaction_dt) as min_transaction_dt,
    max(transaction_dt) as max_transaction_dt,
    (max(transaction_dt) - min(transaction_dt)) / 86400.0 as days_covered,
    max(week_index) + 1 as n_weekly_windows,
    cast(sum(transaction_amt) as double) as total_amount,
    cast(sum(transaction_amt) filter (where is_fraud = 1) as double) as fraud_amount
from {{ ref('mart_model_features') }}
group by split
order by min_transaction_dt
