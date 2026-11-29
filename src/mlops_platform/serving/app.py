"""Online scoring service.

The service resolves ``models:/<name>@champion`` at startup, so promotions and
rollbacks are applied by a rolling restart, with no image rebuild. Sampled
prediction events feed the drift monitor.
"""

from __future__ import annotations

import json
import logging
import os
import random
import sys
import threading
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)
from pydantic import BaseModel, Field

from mlops_platform import __version__
from mlops_platform.schema import FEATURES, CreditApplication

log = logging.getLogger("mlops_platform.serving")

# Risk bands used by downstream decisioning. Thresholds are business policy,
# kept outside the model so they can change without retraining.
_BANDS = ((0.15, "low"), (0.35, "medium"), (1.01, "high"))


class Scorer(Protocol):
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray: ...


@dataclass(frozen=True)
class LoadedModel:
    scorer: Scorer
    name: str
    version: str
    uri: str


def load_from_registry(uri: str) -> LoadedModel:
    """Load a model and resolve the concrete version behind an alias, for observability."""
    import mlflow
    from mlflow.tracking import MlflowClient

    scorer = mlflow.sklearn.load_model(uri)
    name, version = "unknown", "unknown"
    if uri.startswith("models:/"):
        ref = uri.removeprefix("models:/")
        if "@" in ref:
            name, alias = ref.split("@", 1)
            version = str(MlflowClient().get_model_version_by_alias(name, alias).version)
        elif "/" in ref:
            name, version = ref.split("/", 1)
    return LoadedModel(scorer, name, version, uri)


class PredictRequest(BaseModel):
    records: list[CreditApplication] = Field(min_length=1, max_length=1_000)


class Prediction(BaseModel):
    default_probability: float
    risk_band: str


class PredictResponse(BaseModel):
    model: str
    model_version: str
    predictions: list[Prediction]


class ServiceMetrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "scoring_requests_total", "Scoring requests", ["status"], registry=self.registry
        )
        self.records = Counter("scoring_records_total", "Records scored", registry=self.registry)
        self.latency = Histogram(
            "scoring_request_duration_seconds",
            "Scoring request latency",
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5),
            registry=self.registry,
        )
        self.scores = Histogram(
            "scoring_default_probability",
            "Distribution of predicted default probability",
            buckets=(0.05, 0.1, 0.15, 0.2, 0.3, 0.35, 0.5, 0.7, 0.9),
            registry=self.registry,
        )
        self.model_info = Gauge(
            "scoring_model_info",
            "Model currently served (value is always 1)",
            ["model", "version"],
            registry=self.registry,
        )


class PredictionLogger:
    """Writes sampled prediction events as JSON lines.

    ``path`` may be a file (local demo, docker compose) or ``-`` for stdout, where the
    cluster log pipeline ships events to object storage for the drift job.
    """

    def __init__(self, target: str | None, sample_rate: float, seed: int | None = None) -> None:
        self._target = target
        self._sample_rate = sample_rate
        self._rng = random.Random(seed)  # noqa: S311 - sampling, not security
        self._lock = threading.Lock()

    def log(self, records: list[dict[str, Any]], scores: list[float], version: str) -> None:
        if not self._target:
            return
        now = datetime.now(UTC).isoformat(timespec="milliseconds")
        lines = [
            json.dumps({"ts": now, "model_version": version, "score": round(s, 6), **r})
            for r, s in zip(records, scores, strict=True)
            if self._rng.random() < self._sample_rate
        ]
        if not lines:
            return
        payload = "\n".join(lines) + "\n"
        with self._lock:
            if self._target == "-":
                sys.stdout.write(payload)
                sys.stdout.flush()
            else:
                with Path(self._target).open("a", encoding="utf-8") as fh:
                    fh.write(payload)


def _band(probability: float) -> str:
    return next(label for upper, label in _BANDS if probability < upper)


def create_app(loader: Callable[[], LoadedModel] | None = None) -> FastAPI:
    model_uri = os.environ.get("MODEL_URI", "models:/credit-default@champion")
    load = loader or (lambda: load_from_registry(model_uri))
    service_metrics = ServiceMetrics()
    predictions_log = PredictionLogger(
        os.environ.get("PREDICTION_LOG_PATH"),
        float(os.environ.get("PREDICTION_LOG_SAMPLE_RATE", "1.0")),
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Load in the background with backoff instead of crashing: if the registry is
        # briefly unavailable (or no champion exists yet) the pod stays alive and
        # simply reports not-ready, so Kubernetes keeps it out of the Service.
        app.state.model = None
        stop = threading.Event()

        def load_with_retry() -> None:
            delay = 1.0
            while not stop.is_set():
                try:
                    model = load()
                except Exception as exc:  # registry down, alias missing, network blip
                    log.warning("model load failed (%s); retrying in %.0fs", exc, delay)
                    stop.wait(delay)
                    delay = min(delay * 2, 30.0)
                    continue
                app.state.model = model
                service_metrics.model_info.labels(model.name, model.version).set(1)
                log.info("serving %s version %s from %s", model.name, model.version, model.uri)
                return

        loader_thread = threading.Thread(target=load_with_retry, name="model-loader", daemon=True)
        loader_thread.start()
        yield
        stop.set()

    app = FastAPI(title="credit-default scoring", version=__version__, lifespan=lifespan)

    def current_model(request: Request) -> LoadedModel:
        model: LoadedModel | None = request.app.state.model
        if model is None:
            raise HTTPException(status_code=503, detail="model is still loading")
        return model

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request, response: Response) -> dict[str, str]:
        if getattr(request.app.state, "model", None) is None:
            response.status_code = 503
            return {"status": "loading"}
        return {"status": "ready"}

    @app.get("/v1/model")
    def model_info(request: Request) -> dict[str, str]:
        model = current_model(request)
        return {"name": model.name, "version": model.version, "uri": model.uri}

    @app.post("/v1/predict")
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        # Sync handler on purpose: FastAPI runs it in a worker thread, so CPU-bound
        # inference never blocks the event loop.
        model = current_model(request)
        start = time.perf_counter()
        try:
            records = [r.model_dump() for r in body.records]
            frame = pd.DataFrame.from_records(records, columns=FEATURES)
            scores = [float(p) for p in model.scorer.predict_proba(frame)[:, 1]]
        except Exception:
            service_metrics.requests.labels("error").inc()
            raise
        service_metrics.latency.observe(time.perf_counter() - start)
        service_metrics.requests.labels("ok").inc()
        service_metrics.records.inc(len(scores))
        for s in scores:
            service_metrics.scores.observe(s)
        predictions_log.log(records, scores, model.version)
        return PredictResponse(
            model=model.name,
            model_version=model.version,
            predictions=[
                Prediction(default_probability=round(s, 6), risk_band=_band(s)) for s in scores
            ],
        )

    @app.get("/metrics")
    def prometheus_metrics() -> Response:
        return Response(generate_latest(service_metrics.registry), media_type=CONTENT_TYPE_LATEST)

    return app
