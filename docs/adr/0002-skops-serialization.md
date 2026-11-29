# ADR 0002: skops serialization with an explicit trusted-types allow-list

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

Pickle executes arbitrary code when a file is loaded. Model artifacts travel from
training environments, where many people can write, to production scoring pods, so a
tampered artifact would mean remote code execution inside the serving tier.

## Decision

Models are logged with `serialization_format="skops"`. The only allow-listed type is
`sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor`, the one type our
estimator produces that skops does not trust by default. The allow-list is stored with the
model and enforced again at load time.

## Consequences

- Loading a model cannot execute arbitrary code.
- Adding a new estimator type is deliberate: someone must review and allow-list its types.
- `TreePredictor` stores raw node indices that scikit-learn does not bounds-check, so a
  crafted file could still crash a process. That residual risk is accepted because
  artifacts are only read from our own registry, and write access to it is restricted to
  the training pipeline identity.
