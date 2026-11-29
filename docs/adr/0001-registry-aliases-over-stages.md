# ADR 0001: Model registry aliases instead of stages

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

MLflow's stage API (`Staging`, `Production`, `Archived`) is deprecated. Stages also have
practical problems: there is one global "Production" slot, a transition records nothing
about who approved it, and serving code that loads "the Production model" cannot express
the champion/challenger pattern or a fast rollback target.

## Decision

- Promotion state is held in registered-model aliases: `challenger` (passed the gate),
  `champion` (serving) and `previous-champion` (rollback target).
- Serving always loads `models:/<name>@champion` and resolves the concrete version at
  startup, exporting it as the `scoring_model_info` metric.
- Every decision is written to the model version as tags: `gate.*`, `approved_by`,
  `approved_at`, `rolled_back_by`, plus lineage (`git_sha`, `data_fingerprint`,
  `trained_by`).

## Consequences

- Promotion and rollback are metadata changes followed by a rolling restart, with no
  image rebuild. Measured recovery time is the time it takes to roll the pods.
- The registry becomes the audit trail: one query answers "what was serving on date X,
  who approved it and what evidence supported it".
- Aliases are per registered model; separate environments use separate registries (or a
  per-environment model name) rather than sharing one alias namespace.
