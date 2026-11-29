from __future__ import annotations

import pandas as pd
import pytest

from mlops_platform import data
from mlops_platform.schema import NUMERIC_BOUNDS, TARGET, CreditApplication, validate_frame


def test_generated_data_satisfies_contract() -> None:
    assert validate_frame(data.generate(1_000, seed=1)) == []


def test_contract_reports_every_violation() -> None:
    frame = data.generate(50, seed=1)
    frame.loc[0, "debt_to_income"] = 1.5
    frame.loc[1, "region"] = "mars"
    frame.loc[2, "income"] = None
    violations = validate_frame(frame)
    assert any(v.startswith("debt_to_income: 1 values outside") for v in violations)
    assert "region: unknown categories ['mars']" in violations
    assert "income: 1 null values" in violations


def test_contract_reports_missing_columns() -> None:
    assert validate_frame(pd.DataFrame({"income": [1.0]}))[0].startswith("missing columns")


def test_request_model_bounds_match_contract() -> None:
    """The online request model and the batch validator must never disagree."""
    for name, (low, high) in NUMERIC_BOUNDS.items():
        metadata = CreditApplication.model_fields[name].metadata
        ge = next(m.ge for m in metadata if hasattr(m, "ge"))
        le = next(m.le for m in metadata if hasattr(m, "le"))
        assert (ge, le) == (low, high), name


def test_generator_is_deterministic_and_fingerprinted() -> None:
    a, b = data.generate(300, seed=3), data.generate(300, seed=3)
    pd.testing.assert_frame_equal(a, b)
    assert data.fingerprint(a) == data.fingerprint(b)
    assert data.fingerprint(a) != data.fingerprint(data.generate(300, seed=4))


def test_default_rate_is_realistic() -> None:
    assert 0.05 < data.generate(20_000, seed=0)[TARGET].mean() < 0.30


def test_drift_shifts_risk_features() -> None:
    base = data.generate(5_000, seed=0)
    shifted = data.generate(5_000, seed=0, drift=1.0)
    assert shifted["credit_utilization"].mean() > base["credit_utilization"].mean()
    assert shifted["income"].median() < base["income"].median()
    assert shifted[TARGET].mean() > base[TARGET].mean()


@pytest.mark.parametrize(("n", "drift"), [(0, 0.0), (10, 1.5)])
def test_generator_rejects_bad_arguments(n: int, drift: float) -> None:
    with pytest.raises(ValueError, match="must"):
        data.generate(n, drift=drift)
