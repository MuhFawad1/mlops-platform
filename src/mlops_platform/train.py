"""Training step: validate data, fit, score a holdout, log lineage, register a version."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import mlflow
import pandas as pd
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from mlops_platform import data, drift, metrics, registry
from mlops_platform.config import PipelineConfig
from mlops_platform.schema import (
    CATEGORICAL_FEATURES,
    FEATURES,
    NUMERIC_FEATURES,
    TARGET,
    validate_frame,
)

SKOPS_TRUSTED_TYPES = ["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"]


class DataContractError(ValueError):
    """Raised when a training batch violates the feature contract."""


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    model_version: str
    metrics: metrics.ModelMetrics
    data_fingerprint: str


def build_model(hyperparameters: dict[str, Any], seed: int) -> Pipeline:
    """Feature transforms and estimator ship as one artifact: no training/serving skew."""
    features = ColumnTransformer(
        [
            # Gradient-boosted trees are scale-invariant, so numerics pass through untouched.
            ("numeric", "passthrough", NUMERIC_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    estimator = HistGradientBoostingClassifier(random_state=seed, **hyperparameters)
    return Pipeline([("features", features), ("model", estimator)])


def train(
    cfg: PipelineConfig,
    *,
    tracking_uri: str,
    frame: pd.DataFrame | None = None,
) -> TrainResult:
    client = registry.connect(tracking_uri)
    dataset = frame if frame is not None else data.generate(cfg.train_rows, seed=cfg.seed)
    violations = validate_frame(dataset)
    if violations:
        raise DataContractError("; ".join(violations))

    train_df, holdout_df = train_test_split(
        dataset, test_size=0.2, random_state=cfg.seed, stratify=dataset[TARGET]
    )
    model = build_model(cfg.hyperparameters, cfg.seed)
    model.fit(train_df[FEATURES], train_df[TARGET])
    holdout_scores = model.predict_proba(holdout_df[FEATURES])[:, 1]
    holdout_metrics = metrics.compute(
        holdout_df[TARGET], holdout_scores, holdout_df[cfg.segment_column]
    )

    lineage = {
        "git_sha": registry.git_sha(),
        "data_fingerprint": data.fingerprint(dataset),
        "trained_by": registry.actor(),
    }
    registry.ensure_experiment(cfg.experiment, tracking_uri)
    with mlflow.start_run(run_name=f"train-{cfg.model_name}") as run:
        mlflow.set_tags({**lineage, "pipeline": "continuous-training"})
        mlflow.log_params(
            {
                "seed": cfg.seed,
                "train_rows": len(train_df),
                "holdout_rows": len(holdout_df),
                **{f"hp.{k}": v for k, v in cfg.hyperparameters.items()},
            }
        )
        mlflow.log_metrics(holdout_metrics.flat())
        mlflow.log_dict(drift.build_reference(train_df[FEATURES]), "reference/feature_stats.json")
        mlflow.log_dict(cfg.model_dump(), "config/pipeline.json")
        # Numeric inputs are declared as doubles so a missing value at inference time
        # fails validation explicitly instead of breaking an integer schema.
        example = train_df[FEATURES].head(5).astype(dict.fromkeys(NUMERIC_FEATURES, "float64"))
        signature = infer_signature(example, model.predict_proba(example)[:, 1])
        info = mlflow.sklearn.log_model(
            model,
            name="model",
            signature=signature,
            input_example=example,
            registered_model_name=cfg.model_name,
            # skops (not pickle): loading a model cannot execute arbitrary code.
            # Only the one tree type this estimator produces is allow-listed.
            serialization_format="skops",
            skops_trusted_types=SKOPS_TRUSTED_TYPES,
        )

    version = str(info.registered_model_version)
    for key, value in lineage.items():
        client.set_model_version_tag(cfg.model_name, version, key, value)
    return TrainResult(run.info.run_id, version, holdout_metrics, lineage["data_fingerprint"])
