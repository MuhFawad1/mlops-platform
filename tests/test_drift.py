from __future__ import annotations

import math

import numpy as np
import pytest

from mlops_platform import data, drift
from mlops_platform.schema import FEATURES


@pytest.fixture(scope="module")
def reference() -> dict[str, object]:
    return drift.build_reference(data.generate(5_000, seed=1)[FEATURES])


def test_psi_is_zero_for_identical_distributions() -> None:
    assert drift.psi(np.array([0.5, 0.5]), np.array([0.5, 0.5])) == pytest.approx(0.0)


def test_psi_matches_hand_computed_value() -> None:
    expected = 0.2 * math.log(0.7 / 0.5) + (-0.2) * math.log(0.3 / 0.5)
    assert drift.psi(np.array([0.5, 0.5]), np.array([0.7, 0.3])) == pytest.approx(expected)


def test_out_of_range_values_land_in_outer_bins() -> None:
    shares = drift.bin_shares(np.array([-5.0, 0.5, 1.5, 99.0]), np.array([0.0, 1.0, 2.0, 3.0]))
    assert shares.tolist() == [0.5, 0.25, 0.25]


def test_same_population_is_stable(reference: dict[str, object]) -> None:
    report = drift.detect(reference, data.generate(3_000, seed=2)[FEATURES])
    assert not report.retrain_recommended
    assert report.alerting == []


def test_shifted_population_recommends_retraining(reference: dict[str, object]) -> None:
    report = drift.detect(reference, data.generate(3_000, seed=2, drift=0.8)[FEATURES])
    assert report.retrain_recommended
    assert {"credit_utilization", "debt_to_income"} <= set(report.alerting)


def test_category_mix_change_is_detected(reference: dict[str, object]) -> None:
    current = data.generate(3_000, seed=2)[FEATURES]
    current["region"] = "west"
    report = drift.detect(reference, current, min_alerting_features=1)
    assert "region" in report.alerting
    assert report.retrain_recommended


def test_report_renders_every_feature(reference: dict[str, object]) -> None:
    report = drift.detect(reference, data.generate(1_000, seed=3)[FEATURES])
    markdown = report.to_markdown()
    assert all(f"| {feature} |" in markdown for feature in FEATURES)
    assert report.to_dict()["rows"] == 1_000
