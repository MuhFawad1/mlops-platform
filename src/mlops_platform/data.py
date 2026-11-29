"""Synthetic but realistic credit-default data.

A deterministic generator keeps the pipeline runnable anywhere (laptop, CI runner,
air-gapped cluster) and lets us inject controlled drift to exercise the monitoring
loop end to end. In a real deployment this module is replaced by a feature-store read.
"""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

from mlops_platform.schema import EMPLOYMENT_TYPES, FEATURES, REGIONS, TARGET

_EMPLOYMENT_RISK = {"salaried": -0.4, "self_employed": 0.1, "contract": 0.3, "unemployed": 1.2}


def generate(n: int, *, seed: int = 0, drift: float = 0.0) -> pd.DataFrame:
    """Generate ``n`` loan applications with a binary ``defaulted`` label.

    ``drift`` in [0, 1] shifts the population toward a riskier macro environment:
    lower incomes, higher utilisation and debt load, and more delinquencies.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0.0 <= drift <= 1.0:
        raise ValueError("drift must be within [0, 1]")

    rng = np.random.default_rng(seed)
    employment = rng.choice(EMPLOYMENT_TYPES, size=n, p=[0.62, 0.18, 0.15, 0.05])
    region = rng.choice(REGIONS, size=n, p=[0.27, 0.25, 0.22, 0.26])
    income = np.round(rng.lognormal(mean=11.0 - 0.35 * drift, sigma=0.45, size=n), 2)
    debt_to_income = rng.beta(2.0 + 1.5 * drift, 5.0, size=n)
    credit_utilization = rng.beta(2.0 + 2.0 * drift, 3.5, size=n)
    num_delinquencies = rng.poisson(0.35 + 0.6 * drift, size=n)
    account_age_months = rng.integers(3, 360, size=n)
    num_open_accounts = rng.poisson(5, size=n) + 1
    loan_amount = np.round(rng.lognormal(mean=9.6, sigma=0.6, size=n), 2)

    employment_risk = np.array([_EMPLOYMENT_RISK[e] for e in employment])
    logit = (
        -3.0
        + 2.6 * debt_to_income
        + 2.2 * credit_utilization
        + 0.55 * num_delinquencies
        - 0.004 * account_age_months
        + 0.000006 * loan_amount
        - 0.35 * np.log(income / 60_000)
        + employment_risk
        + rng.normal(0.0, 0.6, size=n)
    )
    defaulted = rng.binomial(1, 1.0 / (1.0 + np.exp(-logit)))

    frame = pd.DataFrame(
        {
            "income": income,
            "debt_to_income": np.round(debt_to_income, 4),
            "credit_utilization": np.round(credit_utilization, 4),
            "num_delinquencies": num_delinquencies.astype(int),
            "account_age_months": account_age_months.astype(int),
            "num_open_accounts": num_open_accounts.astype(int),
            "loan_amount": loan_amount,
            "employment_type": employment.astype(str),
            "region": region.astype(str),
            TARGET: defaulted.astype(int),
        }
    )
    return frame[[*FEATURES, TARGET]]


def fingerprint(df: pd.DataFrame) -> str:
    """Stable content hash, recorded as dataset lineage on every model version."""
    hashed = pd.util.hash_pandas_object(df, index=False).to_numpy()
    return hashlib.sha256(hashed.tobytes()).hexdigest()[:16]
