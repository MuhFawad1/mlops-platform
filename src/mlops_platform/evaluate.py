"""Quality gate: compare a candidate model version with the current champion.

Both models are scored on the same fixed golden set, so the comparison is fair and
repeatable. The decision and every individual check are written back to the model
version as tags, which makes the registry the audit trail for model risk review.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from mlops_platform import data, metrics, registry
from mlops_platform.config import GatePolicy, PipelineConfig
from mlops_platform.schema import FEATURES, TARGET


@dataclass(frozen=True)
class Check:
    name: str
    passed: bool
    observed: float
    threshold: float
    rationale: str


@dataclass(frozen=True)
class GateReport:
    model_name: str
    candidate_version: str
    champion_version: str | None
    candidate: metrics.ModelMetrics
    champion: metrics.ModelMetrics | None
    p95_latency_ms: float
    checks: list[Check]

    @property
    def passed(self) -> bool:
        return all(check.passed for check in self.checks)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"passed": self.passed}

    def to_markdown(self) -> str:
        verdict = "PASSED" if self.passed else "FAILED"
        champion = f"v{self.champion_version}" if self.champion_version else "none (first release)"
        lines = [
            f"## Quality gate {verdict}: `{self.model_name}` v{self.candidate_version}",
            "",
            f"Compared against champion: {champion}",
            "",
            "| Check | Result | Observed | Threshold | Why it matters |",
            "|---|---|---:|---:|---|",
        ]
        for c in self.checks:
            mark = "pass" if c.passed else "**fail**"
            lines.append(
                f"| {c.name} | {mark} | {c.observed:.4f} | {c.threshold:.4f} | {c.rationale} |"
            )
        lines += ["", "| Segment | ROC AUC |", "|---|---:|"]
        lines += [f"| {name} | {auc:.4f} |" for name, auc in self.candidate.segment_roc_auc.items()]
        return "\n".join(lines) + "\n"


def golden_set(cfg: PipelineConfig) -> pd.DataFrame:
    """Fixed evaluation population: same seed on every run, never used for training."""
    return data.generate(cfg.eval_rows, seed=cfg.seed + 10_000)


def p95_latency_ms(model: Pipeline, frame: pd.DataFrame, samples: int = 200) -> float:
    """Single-record latency, which is what the online endpoint pays per request."""
    rows = frame[FEATURES].head(samples)
    timings = []
    for i in range(len(rows)):
        start = time.perf_counter()
        model.predict_proba(rows.iloc[[i]])
        timings.append((time.perf_counter() - start) * 1_000)
    return float(np.percentile(timings, 95))


def run_checks(
    gate: GatePolicy,
    candidate: metrics.ModelMetrics,
    champion: metrics.ModelMetrics | None,
    latency_ms: float,
) -> list[Check]:
    checks = [
        Check(
            "min_roc_auc",
            candidate.roc_auc >= gate.min_roc_auc,
            candidate.roc_auc,
            gate.min_roc_auc,
            "absolute discrimination floor",
        ),
        Check(
            "max_brier",
            candidate.brier <= gate.max_brier,
            candidate.brier,
            gate.max_brier,
            "probabilities are used for pricing, so calibration matters",
        ),
        Check(
            "max_segment_auc_gap",
            candidate.segment_auc_gap <= gate.max_segment_auc_gap,
            candidate.segment_auc_gap,
            gate.max_segment_auc_gap,
            "no region is served materially worse than another",
        ),
        Check(
            "max_p95_latency_ms",
            latency_ms <= gate.max_p95_latency_ms,
            latency_ms,
            gate.max_p95_latency_ms,
            "online scoring latency budget",
        ),
    ]
    if champion is not None:
        floor = champion.roc_auc - gate.max_regression
        checks.append(
            Check(
                "no_regression_vs_champion",
                candidate.roc_auc >= floor,
                candidate.roc_auc,
                floor,
                f"champion ROC AUC is {champion.roc_auc:.4f}",
            )
        )
    return checks


def evaluate(
    cfg: PipelineConfig,
    *,
    tracking_uri: str,
    version: str | None = None,
) -> GateReport:
    client: MlflowClient = registry.connect(tracking_uri)
    name = cfg.model_name
    version = version or str(registry.latest_version(client, name).version)
    candidate_model = mlflow.sklearn.load_model(f"models:/{name}/{version}")
    golden = golden_set(cfg)

    def score(model: Pipeline) -> metrics.ModelMetrics:
        probabilities = model.predict_proba(golden[FEATURES])[:, 1]
        return metrics.compute(golden[TARGET], probabilities, golden[cfg.segment_column])

    candidate_metrics = score(candidate_model)
    champion_version = registry.version_for_alias(client, name, registry.CHAMPION)
    champion_metrics = None
    if champion_version is not None and champion_version != version:
        champion_metrics = score(mlflow.sklearn.load_model(f"models:/{name}/{champion_version}"))

    latency = p95_latency_ms(candidate_model, golden)
    report = GateReport(
        model_name=name,
        candidate_version=version,
        champion_version=champion_version,
        candidate=candidate_metrics,
        champion=champion_metrics,
        p95_latency_ms=latency,
        checks=run_checks(cfg.gate, candidate_metrics, champion_metrics, latency),
    )

    client.set_model_version_tag(
        name, version, "gate.status", "passed" if report.passed else "failed"
    )
    for check in report.checks:
        client.set_model_version_tag(
            name, version, f"gate.{check.name}", f"{check.observed:.4f} vs {check.threshold:.4f}"
        )
    run_id = client.get_model_version(name, version).run_id
    if run_id:
        client.log_dict(run_id, report.to_dict(), "evaluation/gate_report.json")
    if report.passed:
        client.set_registered_model_alias(name, registry.CHALLENGER, version)
    return report
