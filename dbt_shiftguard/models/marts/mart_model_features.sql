-- Model-ready table: raw attributes known at authorisation time + past-only velocity features.
-- `is_fraud`, `split`, `week_index`, ids and entity keys are metadata, never model inputs
-- (enforced in src/shiftguard/data.py).
select
    t.*,
    s.split,
    s.week_index,
    (t.transaction_dt // 3600) % 24 as hour_of_day,
    (t.transaction_dt // 86400) % 7 as day_of_week,
    cast(i.transaction_id is not null as tinyint) as has_identity,
    v.* exclude (transaction_id, transaction_dt),
    {%- for e in ['card', 'cust'] %}
    cast(t.transaction_amt as double) / nullif(v.{{ e }}_amt_mean_7d, 0) as {{ e }}_amt_ratio_7d,
    cast(t.transaction_amt as double) / nullif(v.{{ e }}_amt_mean_expanding, 0)
        as {{ e }}_amt_ratio_expanding,
    {%- endfor %}
    i.* exclude (transaction_id)
from {{ ref('stg_transactions') }} as t
inner join {{ ref('int_chronological_splits') }} as s using (transaction_id)
inner join {{ ref('int_entity_velocity_features') }} as v using (transaction_id)
left join {{ ref('stg_identity') }} as i using (transaction_id)
