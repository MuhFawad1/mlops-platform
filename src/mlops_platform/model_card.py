"""Model card generation for model risk management review.

The card is rendered from registry metadata only (lineage tags, gate results,
approvals), so it cannot drift from what was actually released.
"""

from __future__ import annotations

from mlflow.tracking import MlflowClient

from mlops_platform.evaluate import GateReport

_INTENDED_USE = (
    "Estimate the probability that a consumer loan application defaults within 12 months, "
    "to support (not replace) underwriting decisions. Not for use as the sole basis of an "
    "adverse action; reason codes are produced by the downstream decisioning service."
)
_LIMITATIONS = (
    "- Trained on synthetic data in this reference implementation; recalibrate on real data.\n"
    "- Population drift is monitored with PSI; a sustained shift triggers retraining.\n"
    "- Segment parity is checked on ROC AUC only; extend with approval-rate parity "
    "before production use in lending."
)


def render(client: MlflowClient, report: GateReport) -> str:
    mv = client.get_model_version(report.model_name, report.candidate_version)
    tags = mv.tags
    m = report.candidate
    rows = [
        ("ROC AUC", f"{m.roc_auc:.4f}"),
        ("PR AUC", f"{m.pr_auc:.4f}"),
        ("Brier score", f"{m.brier:.4f}"),
        ("KS statistic", f"{m.ks:.4f}"),
        ("Default rate (golden set)", f"{m.positive_rate:.2%}"),
        ("p95 single-record latency", f"{report.p95_latency_ms:.2f} ms"),
    ]
    metrics_table = "\n".join(f"| {k} | {v} |" for k, v in rows)
    segments = "\n".join(f"| {k} | {v:.4f} |" for k, v in m.segment_roc_auc.items())
    checks = "\n".join(
        f"| {c.name} | {'pass' if c.passed else 'FAIL'} | {c.rationale} |" for c in report.checks
    )
    return f"""# Model card: {report.model_name} v{report.candidate_version}

## Intended use
{_INTENDED_USE}

## Lineage
| Field | Value |
|---|---|
| Source commit | `{tags.get("git_sha", "unknown")}` |
| Training data fingerprint | `{tags.get("data_fingerprint", "unknown")}` |
| Trained by | {tags.get("trained_by", "unknown")} |
| Training run | `{mv.run_id}` |
| Quality gate | {tags.get("gate.status", "not evaluated")} |
| Approved by | {tags.get("approved_by", "pending")} |
| Approved at | {tags.get("approved_at", "pending")} |

## Performance (golden set)
| Metric | Value |
|---|---|
{metrics_table}

## Segment performance
| Segment | ROC AUC |
|---|---|
{segments}

## Release checks
| Check | Result | Rationale |
|---|---|---|
{checks}

## Limitations
{_LIMITATIONS}
"""
