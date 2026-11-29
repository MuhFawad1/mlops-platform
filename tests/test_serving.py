from __future__ import annotations

import json
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sklearn.pipeline import Pipeline

from mlops_platform import data
from mlops_platform.schema import FEATURES, TARGET
from mlops_platform.serving.app import LoadedModel, _band, create_app
from mlops_platform.train import build_model

VALID = {
    "income": 72_000,
    "debt_to_income": 0.31,
    "credit_utilization": 0.42,
    "num_delinquencies": 1,
    "account_age_months": 84,
    "num_open_accounts": 6,
    "loan_amount": 15_000,
    "employment_type": "salaried",
    "region": "west",
}


@pytest.fixture(scope="module")
def model() -> Pipeline:
    frame = data.generate(3_000, seed=5)
    pipeline = build_model({"max_iter": 40}, seed=5)
    pipeline.fit(frame[FEATURES], frame[TARGET])
    return pipeline


@pytest.fixture
def prediction_log(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / "predictions.jsonl"
    monkeypatch.setenv("PREDICTION_LOG_PATH", str(path))
    monkeypatch.setenv("PREDICTION_LOG_SAMPLE_RATE", "1.0")
    return path


@pytest.fixture
def client(model: Pipeline, prediction_log: Path) -> Iterator[TestClient]:
    def loader() -> LoadedModel:
        return LoadedModel(model, "credit-default", "7", "models:/credit-default@champion")

    with TestClient(create_app(loader)) as test_client:  # runs the lifespan (model load)
        wait_until_ready(test_client)
        yield test_client


def wait_until_ready(test_client: TestClient, timeout: float = 10.0) -> None:
    deadline = time.monotonic() + timeout
    while test_client.get("/readyz").status_code != 200:
        if time.monotonic() > deadline:
            pytest.fail("scoring service never became ready")
        time.sleep(0.05)


def test_service_stays_up_and_not_ready_until_model_loads(model: Pipeline) -> None:
    """A registry outage at startup must not crash-loop the pod."""
    attempts = {"count": 0}

    def flaky_loader() -> LoadedModel:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ConnectionError("tracking server unavailable")
        return LoadedModel(model, "credit-default", "8", "models:/credit-default@champion")

    with TestClient(create_app(flaky_loader)) as test_client:
        assert test_client.get("/healthz").status_code == 200
        first = test_client.get("/readyz")
        if first.status_code == 503:  # still in the retry window
            assert first.json() == {"status": "loading"}
            assert test_client.post("/v1/predict", json={"records": [VALID]}).status_code == 503
        wait_until_ready(test_client)
        assert test_client.get("/v1/model").json()["version"] == "8"
    assert attempts["count"] == 2


def test_predict_returns_scores_and_bands(client: TestClient) -> None:
    risky = {**VALID, "credit_utilization": 0.97, "num_delinquencies": 6, "debt_to_income": 0.8}
    response = client.post("/v1/predict", json={"records": [VALID, risky]})
    assert response.status_code == 200
    body = response.json()
    assert (body["model"], body["model_version"]) == ("credit-default", "7")
    safe, risky_pred = body["predictions"]
    assert 0.0 <= safe["default_probability"] <= 1.0
    assert risky_pred["default_probability"] > safe["default_probability"]
    assert {safe["risk_band"], risky_pred["risk_band"]} <= {"low", "medium", "high"}


@pytest.mark.parametrize(
    "payload",
    [
        {"records": [{**VALID, "debt_to_income": 1.7}]},
        {"records": [{**VALID, "region": "mars"}]},
        {"records": [{**VALID, "unexpected": 1}]},
        {"records": []},
    ],
)
def test_contract_violations_are_rejected(client: TestClient, payload: dict[str, object]) -> None:
    assert client.post("/v1/predict", json=payload).status_code == 422


def test_probes_and_model_metadata(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    assert client.get("/readyz").json() == {"status": "ready"}
    assert client.get("/v1/model").json()["version"] == "7"


def test_prometheus_metrics(client: TestClient) -> None:
    client.post("/v1/predict", json={"records": [VALID]})
    text = client.get("/metrics").text
    assert 'scoring_requests_total{status="ok"} 1.0' in text
    assert 'scoring_model_info{model="credit-default",version="7"} 1.0' in text
    assert "scoring_request_duration_seconds_bucket" in text


def test_predictions_are_logged_for_drift_monitoring(
    client: TestClient, prediction_log: Path
) -> None:
    client.post("/v1/predict", json={"records": [VALID, VALID, VALID]})
    events = [json.loads(line) for line in prediction_log.read_text().splitlines()]
    assert len(events) == 3
    assert set(FEATURES) <= set(events[0])
    assert events[0]["model_version"] == "7"


@pytest.mark.parametrize(("p", "band"), [(0.05, "low"), (0.2, "medium"), (0.9, "high")])
def test_risk_bands(p: float, band: str) -> None:
    assert _band(p) == band
