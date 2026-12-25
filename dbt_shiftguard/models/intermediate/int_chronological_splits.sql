-- Strict chronological 4-way split on transaction_dt (docs/SPEC.md section c). No shuffling.
with bounds as (
    select
        min(transaction_dt) as t_min,
        max(transaction_dt) as t_max,
        cast(max(transaction_dt) - min(transaction_dt) as double) as span
    from {{ ref('stg_transactions') }}
),

edges as (
    select
        t_max,
        t_min + {{ var('train_end') }} * span as t_calibration,
        t_min + {{ var('calibration_end') }} * span as t_validation,
        t_min + {{ var('validation_end') }} * span as t_test
    from bounds
)

select
    t.transaction_id,
    t.transaction_dt,
    case
        when t.transaction_dt < e.t_calibration then 'train'
        when t.transaction_dt < e.t_validation then 'calibration'
        when t.transaction_dt < e.t_test then 'validation'
        else 'test'
    end as split,
    -- Weekly windows counted from the start of the row's own split.
    cast(floor((
        t.transaction_dt - case
            when t.transaction_dt < e.t_calibration then (select t_min from bounds)
            when t.transaction_dt < e.t_validation then e.t_calibration
            when t.transaction_dt < e.t_test then e.t_validation
            else e.t_test
        end
    ) / 604800) as integer) as week_index
from {{ ref('stg_transactions') }} as t
cross join edges as e
