-- One typed row per transaction. No filtering, no imputation, no derived statistics.
select
    cast("TransactionID" as bigint) as transaction_id,
    cast("isFraud" as tinyint) as is_fraud,
    cast("TransactionDT" as bigint) as transaction_dt,
    -- Decimal keeps window sums exact, so features never depend on summation order.
    cast("TransactionAmt" as decimal(18, 3)) as transaction_amt,
    "ProductCD" as product_cd,
    cast("card1" as integer) as card1,
    cast(cast("card2" as double) as integer) as card2,
    cast(cast("card3" as double) as integer) as card3,
    "card4" as card4,
    cast(cast("card5" as double) as integer) as card5,
    "card6" as card6,
    cast(cast("addr1" as double) as integer) as addr1,
    cast(cast("addr2" as double) as integer) as addr2,
    cast("dist1" as float) as dist1,
    cast("dist2" as float) as dist2,
    "P_emaildomain" as p_emaildomain,
    "R_emaildomain" as r_emaildomain,
    {%- for i in range(1, 15) %}
    cast("C{{ i }}" as float) as c{{ i }},
    {%- endfor %}
    {%- for i in range(1, 16) %}
    cast("D{{ i }}" as float) as d{{ i }},
    {%- endfor %}
    {%- for i in range(1, 10) %}
    "M{{ i }}" as m{{ i }},
    {%- endfor %}
    {%- for i in range(1, 340) %}
    cast("V{{ i }}" as float) as v{{ i }}{{ "," if not loop.last }}
    {%- endfor %}
from {{ source('ieee_cis', 'train_transaction') }}
