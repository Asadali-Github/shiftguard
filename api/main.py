"""ShiftGuard scoring API.

SHIFTGUARD_DEMO_MODE=1 loads the committed SYNTHETIC bundle, so the service starts without Kaggle
data. Without it, the service needs the real bundle that scripts/run_experiment.py writes.
"""

import csv
import os
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException, Request

from api.schemas import (
    BatchRequest,
    BatchResponse,
    DriftResponse,
    HealthResponse,
    ScoreRequest,
    ScoreResponse,
    Transaction,
)
from api.telemetry import DecisionLog
from shiftguard import __version__
from shiftguard.serving import ServingBundle

ROOT = Path(__file__).resolve().parents[1]
DRIFT_CSV = ROOT / "results" / "drift_monitoring_windows.csv"


def is_demo_mode() -> bool:
    return os.environ.get("SHIFTGUARD_DEMO_MODE", "0") == "1"


def load_bundle() -> ServingBundle:
    folder = ROOT / "artifacts" / ("demo" if is_demo_mode() else "full")
    if not (folder / "bundle.json").exists():
        raise RuntimeError(
            "No trained bundle in artifacts/full. Run scripts/run_experiment.py on the real data, "
            "or set SHIFTGUARD_DEMO_MODE=1 to use the synthetic demo bundle."
        )
    return ServingBundle.load(folder)


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.bundle = load_bundle()
    default = ROOT / "data" / "processed" / "telemetry.duckdb"
    path = os.environ.get("SHIFTGUARD_TELEMETRY_PATH", str(default))
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    app.state.log = DecisionLog(path)
    yield
    app.state.log.close()


app = FastAPI(
    title="ShiftGuard",
    version=__version__,
    description="Calibrated, cost-aware fraud decisions under a fixed analyst review budget.",
    lifespan=lifespan,
)


def _check_features(bundle: ServingBundle, transaction: Transaction) -> None:
    known = set(bundle.features) - {"transaction_amt"}
    if unknown := sorted(set(transaction.features) - known):
        raise HTTPException(422, f"Unknown features: {unknown[:5]}")
    for name, value in transaction.features.items():
        is_text = name in bundle.encoder.levels
        if value is not None and isinstance(value, str) != is_text:
            raise HTTPException(422, f"Feature {name} must be {'text' if is_text else 'a number'}")


def _score(
    request: Request, transactions: list[Transaction], budget: float, batch: bool
) -> list[ScoreResponse]:
    bundle: ServingBundle = request.app.state.bundle
    for t in transactions:
        _check_features(bundle, t)
    amounts = np.array([t.amount for t in transactions])
    results = bundle.score([t.features for t in transactions], amounts, budget, batch)
    request.app.state.log.write(transactions, results, budget, bundle.synthetic)
    return [
        ScoreResponse(
            transaction_id=t.transaction_id,
            n_features_supplied=sum(v is not None for v in t.features.values()),
            synthetic_model=bundle.synthetic,
            **r,
        )
        for t, r in zip(transactions, results, strict=True)
    ]


@app.get("/health")
def health(request: Request) -> HealthResponse:
    bundle: ServingBundle = request.app.state.bundle
    return HealthResponse(
        status="ok",
        version=__version__,
        demo_mode=is_demo_mode(),
        synthetic_model=bundle.synthetic,
        n_model_features=len(bundle.features),
    )


@app.post("/score")
def score(body: ScoreRequest, request: Request) -> ScoreResponse:
    """Score one transaction. Escalation uses a cut-off tuned on past weeks, not a hard cap."""
    return _score(request, [body], body.budget, batch=False)[0]


@app.post("/score/batch")
def score_batch(body: BatchRequest, request: Request) -> BatchResponse:
    """Score a batch and escalate at most floor(budget x batch size) transactions."""
    results = _score(request, body.transactions, body.budget, batch=True)
    return BatchResponse(
        budget=body.budget,
        review_capacity=int(np.floor(body.budget * len(results) + 1e-9)),
        n_escalated=sum(r.action == "ESCALATE_TO_ANALYST" for r in results),
        synthetic_model=results[0].synthetic_model,
        results=results,
    )


@app.get("/drift/summary")
def drift_summary(request: Request) -> DriftResponse:
    """Offline out-of-time evaluation (real data) plus live statistics from the decision log."""
    with DRIFT_CSV.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    bundle: ServingBundle = request.app.state.bundle
    return DriftResponse(
        offline_evaluation_source="Real IEEE-CIS run: results/drift_monitoring_windows.csv",
        offline_evaluation=rows,
        live=request.app.state.log.summary(bundle.score_reference, bundle.synthetic),
    )
