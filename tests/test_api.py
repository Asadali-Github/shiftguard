"""Contract tests for the API, run against the committed synthetic demo bundle."""

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from api import main

EXAMPLE = json.loads((main.ROOT / "artifacts/demo/example_request.json").read_text())


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("SHIFTGUARD_DEMO_MODE", "1")
    monkeypatch.setenv("SHIFTGUARD_TELEMETRY_PATH", ":memory:")
    with TestClient(main.app) as c:
        yield c


def _batch(n):
    """Varies the strongest synthetic feature so the batch holds easy and hard cases."""
    rows = []
    for i, v1 in enumerate(np.linspace(-3, 4, n)):
        features = EXAMPLE["features"] | {"v1": float(v1), "v2": float(v1)}
        rows.append({"transaction_id": f"t{i}", "amount": 50.0 + 10 * i, "features": features})
    return rows


def test_health_says_the_model_is_synthetic(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["demo_mode"] is True
    assert body["synthetic_model"] is True


def test_score_contract(client):
    response = client.post("/score", json=EXAMPLE)
    assert response.status_code == 200
    body = response.json()
    assert body["transaction_id"] == EXAMPLE["transaction_id"]
    assert body["action"] in {"AUTO_APPROVE", "AUTO_BLOCK", "ESCALATE_TO_ANALYST"}
    assert 0 <= body["probability_low"] <= body["fraud_probability"]
    assert body["fraud_probability"] <= body["probability_high"] <= 1
    assert body["synthetic_model"] is True
    assert body["n_features_supplied"] == len(EXAMPLE["features"])


def test_missing_features_are_allowed(client):
    response = client.post("/score", json={"transaction_id": "x", "amount": 25.0})
    assert response.status_code == 200
    assert response.json()["n_features_supplied"] == 0


@pytest.mark.parametrize("budget", [0.02, 0.05, 0.10])
def test_batch_never_exceeds_the_review_budget(client, budget):
    body = {"transactions": _batch(100), "budget": budget}
    out = client.post("/score/batch", json=body).json()
    assert out["review_capacity"] == round(100 * budget)
    assert 0 < out["n_escalated"] <= out["review_capacity"]
    assert [r["transaction_id"] for r in out["results"]] == [f"t{i}" for i in range(100)]


@pytest.mark.parametrize(
    "change",
    [
        {"amount": -5},
        {"amount": 0},
        {"budget": 0.5},
        {"features": {"is_fraud": 1}},
        {"features": {"transaction_amt": 9}},
        {"features": {"v1": "text"}},
        {"features": {"card4": 3}},
        {"surprise": 1},
        {"transaction_id": ""},
    ],
)
def test_bad_requests_are_rejected(client, change):
    assert client.post("/score", json=EXAMPLE | change).status_code == 422


def test_batch_size_limits(client):
    assert client.post("/score/batch", json={"transactions": []}).status_code == 422
    too_many = [{"transaction_id": str(i), "amount": 1} for i in range(1_001)]
    assert client.post("/score/batch", json={"transactions": too_many}).status_code == 422


def test_drift_summary_reports_real_offline_rows_and_live_decisions(client):
    before = client.get("/drift/summary").json()
    assert before["live"] == {"n_decisions": 0, "synthetic_model": True, "score_psi": None}
    windows = [r["window"] for r in before["offline_evaluation"]]
    assert windows == ["validation", "test_w0", "test_w1", "test_w2", "test_w3"]
    client.post("/score/batch", json={"transactions": _batch(250)})
    live = client.get("/drift/summary").json()["live"]
    assert live["n_decisions"] == 250
    assert live["score_psi"] > 0.2  # the test batch is deliberately unlike the calibration data
    assert sum(live["action_share"].values()) == pytest.approx(1)


def test_startup_without_a_real_bundle_fails_clearly(monkeypatch, tmp_path):
    monkeypatch.setenv("SHIFTGUARD_DEMO_MODE", "0")
    monkeypatch.setattr(main, "ROOT", tmp_path)
    with pytest.raises(RuntimeError, match="SHIFTGUARD_DEMO_MODE=1"), TestClient(main.app):
        pass
