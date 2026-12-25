-- Independent recomputation: rebuild every windowed count and sum with a plain self-join on
-- STRICTLY earlier rows (h.transaction_dt < c.transaction_dt) and compare with the window output.
-- Any future row, current row or same-second peer inside a frame produces a mismatch.
-- Checks all rows on small data and a deterministic 1-in-300 hash sample on the full data.
{%- set windows = {'1h': 3600, '24h': 86400, '7d': 604800, 'expanding': none} %}
with features as (select * from {{ ref('int_entity_velocity_features') }}),

checked as (
    select * from features
    where (select count(*) from features) < 10000 or hash(transaction_id) % 300 = 0
),

history as (
    select f.card_key, f.cust_key, f.transaction_dt, t.transaction_amt
    from features as f inner join {{ ref('stg_transactions') }} as t using (transaction_id)
)
{%- for e in ['card', 'cust'] %},

{{ e }}_recomputed as (
    select
        c.transaction_id,
        max(h.transaction_dt) as previous_dt
        {%- for w, s in windows.items() %}
        {%- set in_window = "h.transaction_dt is not null" if s is none
            else "h.transaction_dt >= c.transaction_dt - " ~ s %},
        count(*) filter (where {{ in_window }}) as n_{{ w }},
        coalesce(sum(h.transaction_amt) filter (where {{ in_window }}), 0) as amt_{{ w }}
        {%- endfor %}
    from checked as c
    left join history as h
        on c.{{ e }}_key = h.{{ e }}_key and h.transaction_dt < c.transaction_dt
    group by c.transaction_id
)
{%- endfor %}
{% for e in ['card', 'cust'] %}
select '{{ e }}' as entity, c.transaction_id
from checked as c inner join {{ e }}_recomputed as r using (transaction_id)
where c.transaction_dt - r.previous_dt is distinct from c.{{ e }}_seconds_since_prev
    {%- for w in windows %}
    or r.n_{{ w }} != c.{{ e }}_txn_count_{{ w }}
    or r.amt_{{ w }} != c.{{ e }}_amt_sum_{{ w }}
    {%- endfor %}
{{ "union all" if not loop.last }}
{%- endfor %}
