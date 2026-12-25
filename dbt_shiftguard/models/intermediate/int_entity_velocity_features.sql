-- Past-only entity velocity features.
-- Every frame ENDS AT `1 PRECEDING`. transaction_dt is in integer seconds, so the current row and
-- all same-second peers are excluded. The label column is never read in this model.
{%- set entities = ['card', 'cust'] %}
{%- set windows = {'1h': '3600', '24h': '86400', '7d': '604800', 'expanding': 'unbounded'} %}
with keyed as (
    select
        transaction_id,
        transaction_dt,
        transaction_amt,
        concat_ws('|', card1, coalesce(cast(card2 as varchar), 'NA'),
            coalesce(cast(card3 as varchar), 'NA'), coalesce(cast(card5 as varchar), 'NA')
        ) as card_key,
        concat_ws('|', card1, coalesce(cast(addr1 as varchar), 'NA'),
            coalesce(p_emaildomain, 'NA')
        ) as cust_key
    from {{ ref('stg_transactions') }}
)

select
    transaction_id,
    transaction_dt,
    card_key,
    cust_key,
    {%- for e in entities %}
    {%- for w in windows %}
    count(*) over {{ e }}_{{ w }} as {{ e }}_txn_count_{{ w }},
    coalesce(sum(transaction_amt) over {{ e }}_{{ w }}, 0) as {{ e }}_amt_sum_{{ w }},
    avg(transaction_amt) over {{ e }}_{{ w }} as {{ e }}_amt_mean_{{ w }},
    {%- endfor %}
    max(transaction_amt) over {{ e }}_expanding as {{ e }}_amt_max_expanding,
    transaction_dt - max(transaction_dt) over {{ e }}_expanding as {{ e }}_seconds_since_prev
    {{- "," if not loop.last }}
    {%- endfor %}
from keyed
window
    {%- for e in entities %}
    {%- set last_entity = loop.last %}
    {%- for w, seconds in windows.items() %}
    {{ e }}_{{ w }} as (
        partition by {{ e }}_key order by transaction_dt
        range between {{ seconds }} preceding and 1 preceding
    ){{ "," if not (loop.last and last_entity) }}
    {%- endfor %}
    {%- endfor %}
