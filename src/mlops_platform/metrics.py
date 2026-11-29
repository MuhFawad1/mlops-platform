"""Model quality metrics, including per-segment metrics used for parity checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


@dataclass(frozen=True)
class ModelMetrics:
    roc_auc: float
    pr_auc: float
    brier: float
    ks: float
    positive_rate: float
    segment_roc_auc: dict[str, float] = field(default_factory=dict)

    @property
    def segment_auc_gap(self) -> float:
        """Spread between the best- and worst-served segment."""
        if len(self.segment_roc_auc) < 2:
            return 0.0
        values = self.segment_roc_auc.values()
        return max(values) - min(values)

    def flat(self) -> dict[str, float]:
        """Flatten into experiment-tracking metric keys."""
        out = {k: v for k, v in asdict(self).items() if isinstance(v, float)}
        out.update({f"roc_auc.{name}": value for name, value in self.segment_roc_auc.items()})
        out["segment_auc_gap"] = self.segment_auc_gap
        return out


def compute(
    y_true: pd.Series | np.ndarray,
    scores: np.ndarray,
    segments: pd.Series | None = None,
) -> ModelMetrics:
    y = np.asarray(y_true).astype(int)
    s = np.asarray(scores, dtype=float)
    segment_auc: dict[str, float] = {}
    if segments is not None:
        seg = np.asarray(segments).astype(str)
        for name in sorted(set(seg.tolist())):
            mask = seg == name
            if len(set(y[mask].tolist())) == 2:  # AUC is undefined for a single class
                segment_auc[name] = float(roc_auc_score(y[mask], s[mask]))
    return ModelMetrics(
        roc_auc=float(roc_auc_score(y, s)),
        pr_auc=float(average_precision_score(y, s)),
        brier=float(brier_score_loss(y, s)),
        ks=float(ks_2samp(s[y == 1], s[y == 0]).statistic),
        positive_rate=float(y.mean()),
        segment_roc_auc=segment_auc,
    )
