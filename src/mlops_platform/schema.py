"""Feature contract shared by training, validation and serving.

Defining the schema once keeps training and serving from drifting apart.
Training/serving skew is one of the most common silent failures in production ML,
so both the batch validator and the online request model are derived from here.
"""

from __future__ import annotations

from typing import Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

EMPLOYMENT_TYPES: tuple[str, ...] = ("salaried", "self_employed", "contract", "unemployed")
REGIONS: tuple[str, ...] = ("northeast", "southeast", "midwest", "west")

NUMERIC_BOUNDS: dict[str, tuple[float, float]] = {
    "income": (0.0, 5_000_000.0),
    "debt_to_income": (0.0, 1.0),
    "credit_utilization": (0.0, 1.0),
    "num_delinquencies": (0.0, 50.0),
    "account_age_months": (0.0, 1_200.0),
    "num_open_accounts": (0.0, 200.0),
    "loan_amount": (0.0, 10_000_000.0),
}
CATEGORIES: dict[str, tuple[str, ...]] = {
    "employment_type": EMPLOYMENT_TYPES,
    "region": REGIONS,
}

NUMERIC_FEATURES: list[str] = list(NUMERIC_BOUNDS)
CATEGORICAL_FEATURES: list[str] = list(CATEGORIES)
FEATURES: list[str] = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "defaulted"


class CreditApplication(BaseModel):
    """A single scoring request. Field bounds mirror ``NUMERIC_BOUNDS`` (enforced by tests)."""

    model_config = ConfigDict(extra="forbid")

    income: float = Field(ge=0, le=5_000_000, description="Annual gross income (USD)")
    debt_to_income: float = Field(ge=0, le=1, description="Monthly debt payments / income")
    credit_utilization: float = Field(ge=0, le=1, description="Revolving balance / limit")
    num_delinquencies: int = Field(ge=0, le=50, description="Delinquencies in the last 24 months")
    account_age_months: int = Field(ge=0, le=1_200, description="Age of the oldest account")
    num_open_accounts: int = Field(ge=0, le=200)
    loan_amount: float = Field(ge=0, le=10_000_000, description="Requested amount (USD)")
    employment_type: Literal["salaried", "self_employed", "contract", "unemployed"]
    region: Literal["northeast", "southeast", "midwest", "west"]


def validate_frame(df: pd.DataFrame, *, require_target: bool = True) -> list[str]:
    """Return contract violations for a batch; an empty list means the batch is valid."""
    expected = FEATURES + ([TARGET] if require_target else [])
    missing = [column for column in expected if column not in df.columns]
    if missing:
        return [f"missing columns: {', '.join(missing)}"]
    if df.empty:
        return ["frame is empty"]

    violations: list[str] = []
    for column in expected:
        nulls = int(df[column].isna().sum())
        if nulls:
            violations.append(f"{column}: {nulls} null values")
    for column, (low, high) in NUMERIC_BOUNDS.items():
        out_of_range = int(((df[column] < low) | (df[column] > high)).sum())
        if out_of_range:
            violations.append(f"{column}: {out_of_range} values outside [{low:g}, {high:g}]")
    for column, allowed in CATEGORIES.items():
        unknown = sorted(set(df[column].dropna().astype(str)) - set(allowed))
        if unknown:
            violations.append(f"{column}: unknown categories {unknown}")
    if require_target:
        labels = {int(v) for v in df[TARGET].dropna().unique()}
        if not labels <= {0, 1}:
            violations.append(f"{TARGET}: labels must be 0/1, got {sorted(labels)}")
    return violations
