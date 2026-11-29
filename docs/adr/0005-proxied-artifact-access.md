# ADR 0005: Artifact access only through the tracking server

- **Status:** Accepted
- **Date:** 2026-11-28

## Context

If every training job and scoring pod reads the artifact bucket directly, every one of
them needs a cloud identity with bucket permissions, configured three different ways on
EKS, AKS and GKE. A compromise of any scoring pod would expose every model ever trained.

## Decision

Run the MLflow server with `--serve-artifacts` and `--artifacts-destination` pointing at
S3, Blob Storage or Cloud Storage. Clients upload and download through the server over
HTTP (`mlflow-artifacts:/`). The tracking server's ServiceAccount is the only workload
bound to a cloud identity.

## Consequences

- One identity binding per cloud instead of one per workload; scoring pods have zero
  cloud permissions and do not mount a ServiceAccount token.
- The tracking server sits on the model-download path. It runs two replicas behind a
  Service; scoring pods download once at startup, so request traffic never touches it.
- Measured memory is about 1.3 GiB per server worker, so the server scales out with
  replicas rather than workers (2 workers per pod, 3 GiB limit).
