# Architecture

## Lifecycle

```mermaid
flowchart LR
    subgraph CT["Continuous training (GitHub Actions or Kubernetes Job)"]
        D[Feature data] --> V{Data contract}
        V -- violations --> X[Fail fast]
        V --> T[Train + lineage]
        T --> R[(Model registry<br/>MLflow)]
        R --> G{Quality gate<br/>golden set vs champion}
        G -- fail --> F[Rejected<br/>tags record why]
        G -- pass --> C[alias: challenger]
    end
    C --> A{{Human approval<br/>GitHub environment}}
    A --> P[alias: champion]
    P --> S[Scoring API<br/>models:/credit-default@champion]
    S --> E[Sampled prediction events]
    E --> M{Drift job<br/>PSI vs training reference}
    M -- significant shift --> CT
    S --> O[Prometheus / Grafana]
```

## Components

| Component | Responsibility | Code |
|---|---|---|
| Data contract | One schema for batch validation and online requests; bounds are tested to match | `schema.py` |
| Training | Fit, holdout metrics, lineage tags, drift reference profile, registration | `train.py` |
| Quality gate | Candidate vs champion on a fixed golden set: floor, regression, calibration, segment parity, latency | `evaluate.py` |
| Promotion | Alias moves with approver and timestamp; rollback swaps champion and previous champion | `promote.py` |
| Model card | Rendered only from registry metadata | `model_card.py` |
| Scoring API | FastAPI; readiness-gated model loading with backoff; Prometheus metrics; sampled prediction events | `serving/app.py` |
| Drift monitor | PSI (primary) and KS p-value (secondary) per feature against the reference stored with the model | `drift.py` |

## One base, three clouds

The base manifests are cloud-neutral. Each overlay changes only what is genuinely
cloud-specific; everything else (security context, probes, autoscaling, disruption
budgets, network policy) is identical, so behaviour is the same on every cluster.

| Concern | AWS (EKS) | Azure (AKS) | GCP (GKE) |
|---|---|---|---|
| Identity for the tracking server | EKS Pod Identity | Microsoft Entra Workload ID | Workload Identity Federation for GKE |
| Artifact store | S3 with SSE-KMS | Blob Storage, shared keys disabled | Cloud Storage with CMEK |
| Tracking database | RDS for PostgreSQL | Azure Database for PostgreSQL Flexible Server | Cloud SQL for PostgreSQL (private IP) |
| Secrets | Secrets Manager via External Secrets | Key Vault via External Secrets | Secret Manager via External Secrets |
| Private access to scoring | Internal NLB (AWS Load Balancer Controller) | Internal Azure Load Balancer | Internal passthrough Network LB |
| Image flavor | `<version>-aws` (boto3) | `<version>-azure` (azure-storage-blob, azure-identity) | `<version>-gcp` (google-cloud-storage) |

The `local` overlay runs the same base on OrbStack, kind or Docker Desktop, with SQLite
and `emptyDir` standing in for managed PostgreSQL and object storage.

## Security posture

- **Least privilege for data.** Only the tracking server can reach the artifact store
  (proxied artifacts). Scoring pods have no cloud identity and no ServiceAccount token.
- **Hardened workloads.** The namespace enforces Pod Security `restricted`; containers run
  as a non-root user with a read-only root filesystem and all capabilities dropped.
- **Network.** Default-deny ingress; only namespaces labelled
  `mlops-platform.io/scoring-client=true` (and monitoring) can call the API.
- **Safe model loading.** Models are serialized with skops, not pickle, with a single
  allow-listed type (ADR 0002).
- **Supply chain.** CI actions are pinned to commit SHAs; release images are multi-arch,
  signed keylessly with Sigstore and carry SBOM and SLSA provenance attestations.

## Failure modes

| Failure | Behaviour |
|---|---|
| Tracking server unavailable when a pod starts | Pod stays up, reports not-ready and retries with backoff; the Service routes around it |
| Candidate is worse than the champion | Gate fails; version is tagged `gate.status=failed`; production is untouched |
| A bad model reaches production | `mlops rollback` swaps the aliases; a rolling restart re-resolves `@champion` |
| Input population shifts | Drift job exits with code 2, which triggers continuous training |
| Malformed request | Rejected with 422 by the same contract training uses |
