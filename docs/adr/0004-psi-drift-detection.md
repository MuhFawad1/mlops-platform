# ADR 0004: PSI-based input drift detection

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Credit-default labels arrive up to 12 months after a decision, so online accuracy cannot
be the early warning signal. Input drift is the leading indicator that is available
immediately.

## Decision

- At training time, store a reference profile with the model: decile edges and shares for
  numeric features, category shares for categorical features, and a bounded raw sample.
- The drift job computes the Population Stability Index per feature against that profile
  (stable < 0.10, investigate 0.10 to 0.25, significant > 0.25, the thresholds credit-risk
  teams already use), plus a two-sample KS p-value as a secondary signal.
- Retraining is recommended when at least two features exceed the alert threshold. The
  job exits with code 2 so any scheduler can act on it.

## Consequences

- PSI is cheap, explainable and familiar to model risk reviewers.
- KS becomes over-sensitive with large windows (tiny shifts become "significant"), which
  is why it is secondary and never triggers retraining alone.
- Input drift does not detect concept drift. Delayed-label performance monitoring is on
  the roadmap.
