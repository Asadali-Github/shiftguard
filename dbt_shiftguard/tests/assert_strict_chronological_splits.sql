-- Fails if splits overlap in time, are out of order, are missing, or lose rows in the mart.
with spans as (
    select split, min(transaction_dt) as lo, max(transaction_dt) as hi, count(*) as n
    from {{ ref('mart_model_features') }}
    group by split
),

ordered as (
    select
        spans.*,
        case split when 'train' then 1 when 'calibration' then 2 when 'validation' then 3 else 4
        end as expected_rank,
        row_number() over (order by lo) as actual_rank,
        lag(hi) over (order by lo) as previous_hi
    from spans
)

select 'overlap_or_order' as problem, split as detail
from ordered
where expected_rank != actual_rank or previous_hi >= lo
union all
select 'missing_split', cast(count(*) as varchar) from spans having count(*) != 4
union all
select 'row_count_mismatch', cast(sum(n) as varchar) from spans
having sum(n) != (select count(*) from {{ ref('stg_transactions') }})
