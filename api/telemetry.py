"""Append-only decision log in DuckDB. Stores decisions, never raw features."""

import threading
from datetime import UTC, datetime

import duckdb
import numpy as np

from shiftguard.drift import psi

MIN_ROWS_FOR_PSI = 200

_CREATE = """
create table if not exists decisions (
    scored_at timestamptz, transaction_id varchar, synthetic_model boolean, budget double,
    amount double, raw_score double, fraud_probability double, interval_width double,
    action varchar
)
"""


class DecisionLog:
    def __init__(self, path: str):
        self._lock = threading.Lock()
        self._con = duckdb.connect(path)
        self._con.execute(_CREATE)

    def write(self, transactions, results: list[dict], budget: float, synthetic: bool) -> None:
        now = datetime.now(UTC)
        rows = [
            (
                now,
                t.transaction_id,
                synthetic,
                budget,
                t.amount,
                r["raw_score"],
                r["fraud_probability"],
                r["probability_high"] - r["probability_low"],
                r["action"],
            )
            for t, r in zip(transactions, results, strict=True)
        ]
        with self._lock:
            self._con.executemany("insert into decisions values (?, ?, ?, ?, ?, ?, ?, ?, ?)", rows)

    def summary(self, reference: np.ndarray, synthetic: bool) -> dict:
        """Live monitoring for decisions made by the currently loaded kind of model."""
        with self._lock:
            rows = self._con.execute(
                "select action, raw_score, fraud_probability, interval_width from decisions "
                "where synthetic_model = ?",
                [synthetic],
            ).fetchall()
        out = {"n_decisions": len(rows), "synthetic_model": synthetic, "score_psi": None}
        if not rows:
            return out
        actions, raw, p, width = zip(*rows, strict=True)
        out["action_share"] = {a: actions.count(a) / len(rows) for a in sorted(set(actions))}
        out["mean_fraud_probability"] = float(np.mean(p))
        out["mean_interval_width"] = float(np.mean(width))
        if len(rows) >= MIN_ROWS_FOR_PSI:
            out["score_psi"] = psi(reference, np.array(raw))
        return out

    def close(self) -> None:
        self._con.close()
