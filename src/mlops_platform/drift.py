"""Population Stability Index (PSI) drift detection against training reference statistics.

The reference profile is computed at training time and stored next to the model
artifact, so every model version carries the exact distribution it was trained on.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from mlops_platform.schema import CATEGORICAL_FEATURES, NUMERIC_FEATURES

_EPS = 1e-6
_BINS = 10
_KS_SAMPLE = 2_000


def build_reference(df: pd.DataFrame) -> dict[str, Any]:
    """Profile the training distribution of every feature.

    Numeric features use decile edges from the training data, so each bin holds ~10%
    of the reference population. Categorical features store category shares.
    A bounded sample of raw values is kept for a two-sample KS test.
    """
    rng = np.random.default_rng(0)
    numeric: dict[str, Any] = {}
    for column in NUMERIC_FEATURES:
        values = df[column].to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0.0, 1.0, _BINS + 1)))
        sample = rng.choice(values, size=min(len(values), _KS_SAMPLE), replace=False)
        numeric[column] = {
            "edges": edges.tolist(),
            "expected": bin_shares(values, edges).tolist(),
            "sample": sample.tolist(),
        }
    categorical: dict[str, Any] = {}
    for column in CATEGORICAL_FEATURES:
        shares = df[column].astype(str).value_counts(normalize=True)
        categorical[column] = {"expected": {str(k): float(v) for k, v in shares.items()}}
    return {"version": 1, "rows": len(df), "numeric": numeric, "categorical": categorical}


def bin_shares(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Share of ``values`` per reference bin; out-of-range values land in the outer bins."""
    bins = max(len(edges) - 1, 1)
    idx = np.searchsorted(edges[1:-1], values, side="right")
    counts = np.bincount(idx, minlength=bins).astype(float)
    return counts / max(counts.sum(), 1.0)


def psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(np.asarray(expected, dtype=float), _EPS, None)
    a = np.clip(np.asarray(actual, dtype=float), _EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    psi: float
    status: str
    ks_pvalue: float | None = None


@dataclass(frozen=True)
class DriftReport:
    rows: int
    retrain_recommended: bool
    features: list[FeatureDrift] = field(default_factory=list)

    @property
    def alerting(self) -> list[str]:
        return [f.feature for f in self.features if f.status == "alert"]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self) | {"alerting": self.alerting}

    def to_markdown(self) -> str:
        verdict = "**retrain recommended**" if self.retrain_recommended else "no action needed"
        lines = [
            "## Drift report",
            "",
            f"Rows analysed: {self.rows} - {verdict}",
            "",
            "| Feature | PSI | Status | KS p-value |",
            "|---|---:|---|---:|",
        ]
        for f in sorted(self.features, key=lambda x: x.psi, reverse=True):
            ks = "" if f.ks_pvalue is None else f"{f.ks_pvalue:.4f}"
            lines.append(f"| {f.feature} | {f.psi:.4f} | {f.status} | {ks} |")
        return "\n".join(lines) + "\n"


def _status(score: float, warn: float, alert: float) -> str:
    if score >= alert:
        return "alert"
    if score >= warn:
        return "warn"
    return "stable"


def detect(
    reference: dict[str, Any],
    current: pd.DataFrame,
    *,
    warn: float = 0.10,
    alert: float = 0.25,
    min_alerting_features: int = 2,
) -> DriftReport:
    """Compare a window of production inputs with the training reference."""
    results: list[FeatureDrift] = []
    for column, ref in reference["numeric"].items():
        values = current[column].to_numpy(dtype=float)
        score = psi(np.asarray(ref["expected"]), bin_shares(values, np.asarray(ref["edges"])))
        pvalue = float(ks_2samp(np.asarray(ref["sample"]), values).pvalue)
        results.append(
            FeatureDrift(column, round(score, 4), _status(score, warn, alert), round(pvalue, 6))
        )
    for column, ref in reference["categorical"].items():
        expected: dict[str, float] = ref["expected"]
        observed = current[column].astype(str).value_counts(normalize=True)
        categories = sorted(set(expected) | {str(c) for c in observed.index})
        e = np.array([expected.get(c, 0.0) for c in categories])
        a = np.array([float(observed.get(c, 0.0)) for c in categories])
        score = psi(e, a)
        results.append(FeatureDrift(column, round(score, 4), _status(score, warn, alert)))

    alerting = sum(1 for r in results if r.status == "alert")
    return DriftReport(
        rows=len(current),
        retrain_recommended=alerting >= min_alerting_features,
        features=results,
    )
