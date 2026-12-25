-- Device / network identity attributes. Exists for a subset of transactions only.
{%- set text_ids = [12, 15, 16, 23, 27, 28, 29, 30, 31, 33, 34, 35, 36, 37, 38] %}
select
    cast("TransactionID" as bigint) as transaction_id,
    {%- for i in range(1, 39) %}
    {%- set col = "id_%02d" | format(i) %}
    {% if i in text_ids %}"{{ col }}"{% else %}cast("{{ col }}" as float){% endif %} as {{ col }},
    {%- endfor %}
    "DeviceType" as device_type,
    "DeviceInfo" as device_info
from {{ source('ieee_cis', 'train_identity') }}
