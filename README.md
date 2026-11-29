# mlops-platform

[![CI](https://github.com/MuhFawad1/mlops-platform/actions/workflows/ci.yml/badge.svg)](https://github.com/MuhFawad1/mlops-platform/actions/workflows/ci.yml)
[![Continuous training](https://github.com/MuhFawad1/mlops-platform/actions/workflows/continuous-training.yml/badge.svg)](https://github.com/MuhFawad1/mlops-platform/actions/workflows/continuous-training.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Clouds](https://img.shields.io/badge/deploys%20to-EKS%20%7C%20AKS%20%7C%20GKE-informational)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A production-shaped MLOps platform for a regulated use case, consumer credit-default
risk: continuous training, a champion/challenger quality gate, human-approved promotion
with an audit trail, readiness-gated online serving, and drift monitoring that closes the
loop. One set of Kubernetes manifests deploys to **Amazon EKS, Azure AKS and Google GKE**.

The model is deliberately simple. The platform around it is the point: the controls that
let a bank put a model in front of customers and defend it to auditors.

## What it demonstrates

- **A governed path to production.** Every model version carries its source commit, data
  fingerprint, gate results, approver and approval time as registry tags. The model card
  is rendered from that metadata, so the documentation cannot drift from what shipped.
- **A champion/challenger gate.** The candidate and the current champion are scored on the
  same fixed golden set against five checks: quality floor, no-regression tolerance,
  calibration, per-segment parity and a latency budget.
- **Boring operations.** Promotion and rollback are alias moves plus a rolling restart,
  with no rebuild. If the registry is down, pods stay up and unready and retry with backoff
  instead of crash-looping.
- **Drift that triggers retraining.** PSI and KS per feature, compared against the
  reference profile stored with each model version. Exit code 2 feeds the training
  schedule.
- **Secure by default.**
  - Models are serialized with skops instead of pickle.
  - Pod Security is set to `restricted`, with default-deny NetworkPolicies.
  - Only the tracking server can reach the bucket.
  - Releases are signed multi-arch images with SBOM and provenance attestations.
- **Three clouds, one base.** Kustomize overlays change only identity, storage, load
  balancing and the image flavor.

## Architecture

```mermaid
flowchart LR
    subgraph CT["Continuous training"]
        V{Data contract} --> T[Train + lineage] --> R[(MLflow registry)]
        R --> G{Gate: golden set<br/>vs champion}
        G -- pass --> C[challenger]
    end
    C --> A{{Approval}} --> P[champion]
    P --> S[Scoring API] --> E[Prediction events] --> M{Drift job}
    M -- shift --> CT
    S --> O[Prometheus / Grafana]
```

Details, the cloud-by-cloud table and failure modes are in [docs/architecture.md](docs/architecture.md).

## Quickstart

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```bash
make setup
make pipeline   # train -> quality gate -> promote, into a local SQLite registry
make serve      # http://127.0.0.1:8080/docs
```

```bash
curl -s localhost:8080/v1/predict -H 'content-type: application/json' -d '{
  "records": [{"income": 72000, "debt_to_income": 0.31, "credit_utilization": 0.42,
               "num_delinquencies": 1, "account_age_months": 84, "num_open_accounts": 6,
               "loan_amount": 15000, "employment_type": "salaried", "region": "west"}]}'
```

```json
{"model": "credit-default", "model_version": "1",
 "predictions": [{"default_probability": 0.233491, "risk_band": "medium"}]}
```

### Full stack (Docker Compose)

```bash
make up        # MLflow :5000, scoring :8080, Prometheus :9090, Grafana :3000
make traffic   # replay drifted traffic, then run the drift job
make down
```

### Kubernetes

```bash
make k8s-local                                  # OrbStack, kind or Docker Desktop
kubectl apply -k deploy/k8s/overlays/eks        # or aks / gke
```

## The release flow

| Step | Command | What happens |
|---|---|---|
| Train | `mlops train` | Validates the data contract, trains, logs lineage and the drift reference, registers a version |
| Gate | `mlops evaluate` | Scores candidate and champion on the golden set; on pass, sets the `challenger` alias |
| Approve | GitHub environment `model-approval` | A reviewer approves; their login is recorded on the version |
| Promote | `mlops promote --approver <login>` | `challenger` becomes `champion`; the old champion becomes `previous-champion` |
| Monitor | `mlops drift predictions.jsonl` | PSI per feature; exit code 2 means retrain |
| Roll back | `mlops rollback --approver <login>` | Swaps `champion` and `previous-champion` |

Gate report from an actual run (second release, compared with the champion):

```text
## Quality gate PASSED: `credit-default` v2
Compared against champion: v1
| Check                     | Result | Observed | Threshold |
| min_roc_auc               | pass   |   0.7272 |    0.7000 |
| max_brier                 | pass   |   0.1208 |    0.1500 |
| max_segment_auc_gap       | pass   |   0.0827 |    0.1000 |
| max_p95_latency_ms        | pass   |   2.8825 |   50.0000 |
| no_regression_vs_champion | pass   |   0.7272 |    0.7222 |
```

Drift report after replaying a shifted population:

```text
Rows analysed: 1501 - retrain recommended
| credit_utilization | 0.5279 | alert |
| debt_to_income     | 0.3888 | alert |
| num_delinquencies  | 0.2828 | alert |
| income             | 0.2820 | alert |
```

## CI/CD

| Workflow | What it does |
|---|---|
| [`ci.yml`](.github/workflows/ci.yml) | Ruff, mypy and pytest (96% coverage); renders every overlay and validates it with kubeconform; builds the image and blocks fixable critical CVEs with Trivy |
| [`continuous-training.yml`](.github/workflows/continuous-training.yml) | Weekly or on demand: train, gate, model card in the run summary. Promotion waits for an approver on the `model-approval` environment |
| [`release.yml`](.github/workflows/release.yml) | On a version tag: multi-arch images per cloud flavor, SBOM and SLSA provenance, keyless cosign signatures, GitHub release |

All third-party actions are pinned to commit SHAs and kept current by Dependabot.

## Design decisions

| ADR | Decision |
|---|---|
| [0001](docs/adr/0001-registry-aliases-over-stages.md) | Registry aliases (champion, challenger, previous-champion) instead of deprecated stages |
| [0002](docs/adr/0002-skops-serialization.md) | skops serialization with a one-type allow-list instead of pickle |
| [0003](docs/adr/0003-champion-challenger-golden-set.md) | Champion/challenger gate on a fixed golden set |
| [0004](docs/adr/0004-psi-drift-detection.md) | PSI as the drift signal, KS as secondary |
| [0005](docs/adr/0005-proxied-artifact-access.md) | Only the tracking server can reach the artifact store |

The mapping to model-risk and change-management controls is in
[docs/model-governance.md](docs/model-governance.md); on-call procedures are in
[docs/runbooks](docs/runbooks).

## Repository layout

```text
src/mlops_platform/
  schema.py        data contract (batch + online)
  data.py          synthetic credit data with controllable drift
  train.py         training, lineage, registration
  evaluate.py      champion/challenger quality gate
  promote.py       governed promotion and rollback
  drift.py         PSI / KS drift detection
  model_card.py    model card from registry metadata
  serving/app.py   FastAPI scoring service
  cli.py           `mlops` command
deploy/
  k8s/base         cloud-neutral manifests
  k8s/overlays     eks, aks, gke, local
  compose          Prometheus and Grafana provisioning
docs/              architecture, ADRs, governance, runbooks
```

## Roadmap

- Delayed-label performance monitoring (12-month outcomes) to catch concept drift.
- Shadow scoring of the challenger on live traffic before promotion.
- Point-in-time correct training data from a feature store (Feast).
- Argo Rollouts canary with automated analysis on the score distribution.
- Approval-rate parity and adverse-impact analysis in the gate.

## License

[MIT](LICENSE)
