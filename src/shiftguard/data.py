"""Load the dbt feature mart and prepare model inputs without using later splits."""

from dataclasses import dataclass, field
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

# Ids, label, clock and split labels: never model inputs.
METADATA = (
    "transaction_id",
    "is_fraud",
    "transaction_dt",
    "split",
    "week_index",
    "card_key",
    "cust_key",
)
SPLITS = ("train", "calibration", "validation", "test")


def load_mart(db_path: Path) -> pd.DataFrame:
    """Read the feature mart in time order (transaction_id only breaks same-second ties)."""
    with duckdb.connect(str(db_path), read_only=True) as con:
        frame = con.sql(
            "select * from mart_model_features order by transaction_dt, transaction_id"
        ).df()
    for col in frame.columns.difference(METADATA):
        if pd.api.types.is_numeric_dtype(frame[col]):
            frame[col] = frame[col].astype("float32")
    amount = frame["transaction_amt"].astype("float64").round(3)
    return frame.copy().assign(amount=amount)  # copy() removes column fragmentation


def load_split_summary(db_path: Path) -> pd.DataFrame:
    with duckdb.connect(str(db_path), read_only=True) as con:
        return con.sql("from mart_split_summary order by min_transaction_dt").df()


def feature_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in METADATA and c != "amount"]


@dataclass
class CategoryEncoder:
    """Maps text columns to integer codes learned on Train only.

    Rare Train levels become OTHER; missing and never-seen levels become NaN.
    """

    min_count: int = 100
    levels: dict[str, dict[str, int]] = field(default_factory=dict)

    def fit(self, train: pd.DataFrame, columns: list[str]) -> "CategoryEncoder":
        for col in columns:
            if not pd.api.types.is_numeric_dtype(train[col]):
                counts = train[col].value_counts()
                kept = sorted(counts[counts >= self.min_count].index)
                rare = counts[counts < self.min_count].index
                mapping = {level: i for i, level in enumerate(kept)}
                self.levels[col] = mapping | dict.fromkeys(rare, len(kept))
        return self

    def transform(self, frame: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        encoded = {
            col: frame[col].map(self.levels[col]).astype("float32").to_numpy()
            if col in self.levels
            else frame[col].to_numpy()
            for col in columns
        }
        return pd.DataFrame(encoded, index=frame.index)


def trailing_holdout_mask(transaction_dt: np.ndarray, fraction: float) -> np.ndarray:
    """True for the last `fraction` of the time span (used for early stopping inside Train)."""
    lo, hi = transaction_dt.min(), transaction_dt.max()
    return transaction_dt >= lo + (1 - fraction) * (hi - lo)
