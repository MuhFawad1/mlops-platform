"""Pipeline configuration: model identity, hyperparameters and governance policies."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field


class GatePolicy(BaseModel):
    """Release criteria a candidate must meet before it can become the challenger."""

    model_config = ConfigDict(extra="forbid")

    min_roc_auc: float = 0.70
    max_regression: float = 0.005
    max_brier: float = 0.15
    max_segment_auc_gap: float = 0.10
    max_p95_latency_ms: float = 50.0


class DriftPolicy(BaseModel):
    """PSI thresholds: <0.10 stable, 0.10-0.25 investigate, >0.25 significant shift."""

    model_config = ConfigDict(extra="forbid")

    psi_warn: float = 0.10
    psi_alert: float = 0.25
    min_alerting_features: int = 2


class PipelineConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_name: str = "credit-default"
    experiment: str = "credit-default"
    seed: int = 7
    train_rows: int = 20_000
    eval_rows: int = 5_000
    segment_column: str = "region"
    hyperparameters: dict[str, Any] = Field(
        default_factory=lambda: {
            "max_iter": 200,
            "learning_rate": 0.06,
            "max_leaf_nodes": 31,
            "l2_regularization": 1.0,
        }
    )
    gate: GatePolicy = Field(default_factory=GatePolicy)
    drift: DriftPolicy = Field(default_factory=DriftPolicy)

    @classmethod
    def load(cls, path: Path | None) -> PipelineConfig:
        if path is None or not path.exists():
            return cls()
        return cls.model_validate(yaml.safe_load(path.read_text()) or {})
