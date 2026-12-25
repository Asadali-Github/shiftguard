"""Shared fixtures. Everything here runs on the SYNTHETIC fixture in tests/fixtures/ci_raw."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CI_RAW = ROOT / "tests" / "fixtures" / "ci_raw"
sys.path.insert(0, str(ROOT))


def run_dbt(raw_dir: Path, work_dir: Path, command: str = "run") -> Path:
    """Run dbt against `raw_dir`, writing database, target and logs under `work_dir`."""
    db_path = work_dir / "test.duckdb"
    env = os.environ | {
        "SHIFTGUARD_RAW_DIR": raw_dir.as_posix(),
        "SHIFTGUARD_DB_PATH": db_path.as_posix(),
        "PYTHONUTF8": "1",
    }
    code = "from dbt.cli.main import cli; cli()"
    args = [command, "--project-dir", "dbt_shiftguard", "--profiles-dir", "dbt_shiftguard"]
    args += ["--target", "ci", "--target-path", str(work_dir / "target")]
    args += ["--log-path", str(work_dir / "logs")]
    result = subprocess.run(  # noqa: PLW1510 (return code is asserted below)
        [sys.executable, "-c", code, *args], cwd=ROOT, env=env, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-1000:]
    return db_path


@pytest.fixture(scope="session")
def ci_db(tmp_path_factory) -> Path:
    """DuckDB database built by dbt from the synthetic fixture."""
    return run_dbt(CI_RAW, tmp_path_factory.mktemp("dbt_ci"))
