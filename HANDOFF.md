# Handoff

Status: M0 to M2 complete. Paused at Checkpoint 1 for Asad's approval before M3 to M7.
Nothing has been pushed to GitHub.

## Done
- **M1:** dbt-duckdb project. `dbt build` passes 39/39 on the synthetic fixture and on the full data.
- **M2:** LightGBM, four calibration arms, conformal sets, VoR policy, drift and delayed-label
  recalibration. 65 pytest tests pass. Results are in `results/`; start with `summary_report.md`.

## Commands (from the repository root)
```
uv run dbt build --project-dir dbt_shiftguard --profiles-dir dbt_shiftguard --target ci     # fixture
uv run dbt build --project-dir dbt_shiftguard --profiles-dir dbt_shiftguard --target full   # needs data/raw
uv run python scripts/run_experiment.py                                                     # writes results/
uv run pytest
```

## Key decisions
- The analysis plan (`docs/SPEC.md` section i) was committed before the first real test-set run.
  Do not change models, tuning grids or the primary comparison in response to test results.
- The pre-declared primary comparison is a null result. Report it as one.
- Synthetic runs cannot write to `results/` (guarded by row count).

## Next
- M3 serving, M4 BI marts, M5 docs, M6 to M7 audit, then Checkpoint 2 before any push.

## Not verified yet
- Docker build, GitHub Actions, and a cold clone. They belong to M3 to M7.
