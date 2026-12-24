"""ShiftGuard: drift-resilient, calibrated risk decisioning under temporal distribution shift.

Pipeline: DuckDB + dbt feature store -> LightGBM scorer -> Venn-Abers / conformal
calibration -> cost-sensitive APPROVE / BLOCK / ESCALATE policy under a fixed analyst
review budget, evaluated week by week on out-of-time data. See docs/SPEC.md.
"""

__version__ = "0.1.0"
