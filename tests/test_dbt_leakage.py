"""Leakage checks on the SQL feature layer."""

import re

import duckdb
import pandas as pd
from conftest import CI_RAW, ROOT, run_dbt

VELOCITY_SQL = ROOT / "dbt_shiftguard/models/intermediate/int_entity_velocity_features.sql"


def _table(db, sql):
    with duckdb.connect(str(db), read_only=True) as con:
        return con.sql(sql).df()


def test_velocity_sql_frames_end_one_second_before_the_row():
    sql = re.sub(r"--.*", "", VELOCITY_SQL.read_text(encoding="utf-8")).lower()
    frames = re.findall(r"range between .*? preceding and ([a-z0-9 ]+)", sql)
    assert frames and all(end.strip() == "1 preceding" for end in frames)
    for banned in ("following", "current row", "lead(", "is_fraud", "isfraud", "rows between"):
        assert banned not in sql


def test_appending_future_rows_never_changes_past_features(ci_db, tmp_path):
    """Build with only the first 60% of time, then compare with the build that saw the future."""
    past_dir = tmp_path / "past"
    past_dir.mkdir()
    tx = pd.read_csv(CI_RAW / "train_transaction.csv")
    cutoff = tx["TransactionDT"].quantile(0.6)
    past = tx[tx["TransactionDT"] <= cutoff]
    past.to_csv(past_dir / "train_transaction.csv", index=False)
    identity = pd.read_csv(CI_RAW / "train_identity.csv")
    identity[identity["TransactionID"].isin(past["TransactionID"])].to_csv(
        past_dir / "train_identity.csv", index=False
    )
    past_db = run_dbt(past_dir, tmp_path)
    query = "select * from int_entity_velocity_features order by transaction_id"
    only_past, with_future = _table(past_db, query), _table(ci_db, query)
    with_future = with_future[with_future["transaction_id"].isin(only_past["transaction_id"])]
    assert 0 < len(only_past) < len(tx)
    pd.testing.assert_frame_equal(only_past, with_future.reset_index(drop=True), check_exact=True)


def test_same_second_peers_do_not_see_each_other(ci_db):
    peers = _table(
        ci_db,
        """select transaction_dt, card_key, count(*) n, count(distinct card_txn_count_expanding) d
           from int_entity_velocity_features group by all having count(*) > 1""",
    )
    assert len(peers) > 20  # the fixture plants same-second pairs on purpose
    assert (peers["d"] == 1).all()


def test_split_is_chronological_and_complete(ci_db):
    s = _table(
        ci_db,
        """select split, min(transaction_dt) lo, max(transaction_dt) hi, count(*) n
           from mart_model_features group by split order by lo""",
    )
    assert s["split"].tolist() == ["train", "calibration", "validation", "test"]
    assert (s["hi"].to_numpy()[:-1] < s["lo"].to_numpy()[1:]).all()
    assert s["n"].sum() == 1600
