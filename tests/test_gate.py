from __future__ import annotations

import numpy as np
import pytest

from mlops_platform import metrics
from mlops_platform.config import GatePolicy
from mlops_platform.evaluate import run_checks


def make(
    auc: float, *, brier: float = 0.1, segments: dict[str, float] | None = None
) -> metrics.ModelMetrics:
    return metrics.ModelMetrics(
        roc_auc=auc,
        pr_auc=0.3,
        brier=brier,
        ks=0.3,
        positive_rate=0.12,
        segment_roc_auc=segments if segments is not None else {"east": auc, "west": auc},
    )


def failed(checks: list) -> set[str]:  # type: ignore[type-arg]
    return {c.name for c in checks if not c.passed}


def test_first_release_skips_the_regression_check() -> None:
    checks = run_checks(GatePolicy(), make(0.80), None, 5.0)
    assert "no_regression_vs_champion" not in {c.name for c in checks}
    assert failed(checks) == set()


def test_regression_against_champion_is_rejected() -> None:
    checks = run_checks(GatePolicy(max_regression=0.005), make(0.78), make(0.80), 5.0)
    assert failed(checks) == {"no_regression_vs_champion"}


def test_small_noise_within_tolerance_is_accepted() -> None:
    checks = run_checks(GatePolicy(max_regression=0.005), make(0.797), make(0.80), 5.0)
    assert failed(checks) == set()


def test_unequal_segment_performance_is_rejected() -> None:
    candidate = make(0.80, segments={"east": 0.90, "west": 0.70})
    assert failed(run_checks(GatePolicy(), candidate, None, 5.0)) == {"max_segment_auc_gap"}


def test_calibration_and_latency_budgets() -> None:
    checks = run_checks(GatePolicy(max_p95_latency_ms=10), make(0.8, brier=0.3), None, 25.0)
    assert failed(checks) == {"max_brier", "max_p95_latency_ms"}


def test_metrics_compute_known_values() -> None:
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.4, 0.35, 0.8])
    result = metrics.compute(y, scores)
    assert result.roc_auc == pytest.approx(0.75)
    assert result.positive_rate == pytest.approx(0.5)
    flat = result.flat()
    assert flat["roc_auc"] == pytest.approx(0.75)
    assert flat["segment_auc_gap"] == 0.0
