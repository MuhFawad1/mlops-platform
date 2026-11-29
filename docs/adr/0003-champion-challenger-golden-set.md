# ADR 0003: Champion/challenger gate on a fixed golden set

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Comparing a candidate's holdout metrics with numbers recorded months earlier for the
champion compares different data: any difference may be noise or population change rather
than model quality. Release decisions in a regulated setting must be repeatable and
explainable.

## Decision

On every run, both the candidate and the current champion are scored on the same golden
set (fixed seed, never used for training). The candidate must pass every check:

| Check | Default | Why |
|---|---|---|
| `min_roc_auc` | 0.70 | Absolute discrimination floor |
| `no_regression_vs_champion` | at most 0.005 below champion | Tolerance absorbs noise; anything larger is a real regression |
| `max_brier` | 0.15 | Probabilities feed pricing, so calibration matters |
| `max_segment_auc_gap` | 0.10 | No region is served materially worse than another |
| `max_p95_latency_ms` | 50 ms | Online single-record budget |

Thresholds live in `configs/pipeline.yaml` and change through code review.

## Consequences

- The gate is deterministic: re-running it on the same versions gives the same answer.
- The golden set ages. Refreshing it is a versioned, reviewed change, never a side
  effect of training.
- Segment parity is measured on ROC AUC only. A lending deployment would add
  approval-rate parity and adverse-impact analysis before go-live (see roadmap).
