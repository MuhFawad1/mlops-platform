from __future__ import annotations

import uuid
from pathlib import Path

import pytest

from mlops_platform.config import GatePolicy, PipelineConfig


@pytest.fixture
def tracking_uri(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Isolated SQLite tracking store; artifacts land in tmp_path/mlartifacts."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    return uri


@pytest.fixture
def cfg() -> PipelineConfig:
    """Small, fast configuration with a gate that a healthy model always passes."""
    suffix = uuid.uuid4().hex[:8]
    return PipelineConfig(
        model_name=f"credit-default-{suffix}",
        experiment=f"test-{suffix}",
        train_rows=4_000,
        eval_rows=2_000,
        hyperparameters={"max_iter": 60, "learning_rate": 0.1},
        gate=GatePolicy(
            min_roc_auc=0.6, max_brier=0.2, max_segment_auc_gap=0.25, max_p95_latency_ms=500
        ),
    )
