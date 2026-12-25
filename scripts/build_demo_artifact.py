"""Build the small SYNTHETIC serving bundle in artifacts/demo (used by CI and cold clones).

uv run dbt build --project-dir dbt_shiftguard --profiles-dir dbt_shiftguard --target ci
uv run python -m scripts.build_demo_artifact
"""

import json
import tempfile
from pathlib import Path

import pandas as pd

from scripts.run_experiment import ROOT, run
from shiftguard import config
from shiftguard.data import feature_columns, load_mart

DEMO_DIR = ROOT / "artifacts" / "demo"


def example_request(db_path: Path) -> dict:
    """The highest-amount synthetic test-period row, as a ready-to-send /score body."""
    frame = load_mart(db_path)
    row = frame[frame["split"] == "test"].nlargest(1, "amount").iloc[0]
    features = {
        name: row[name] if isinstance(row[name], str) else round(float(row[name]), 4)
        for name in feature_columns(frame)
        if name != "transaction_amt" and not pd.isna(row[name])
    }
    return {
        "transaction_id": f"synthetic-{row['transaction_id']}",
        "amount": float(row["amount"]),
        "features": features,
    }


def main() -> None:
    db_path = ROOT / "data" / "processed" / "shiftguard_ci.duckdb"
    with tempfile.TemporaryDirectory() as tmp:
        run(db_path, Path(tmp), DEMO_DIR, config.DEMO_LGBM_PARAMS)
    text = json.dumps(example_request(db_path), indent=1) + "\n"
    (DEMO_DIR / "example_request.json").write_text(text, encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
