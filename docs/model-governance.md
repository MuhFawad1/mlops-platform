# Model governance

How the platform's controls map to model risk management (SR 11-7 style) and change
management (SOX ITGC) expectations, and where the evidence for each one lives.

| Control objective | Implementation | Evidence |
|---|---|---|
| Reproducibility | Source commit, data fingerprint and effective config recorded for every run | Run tags `git_sha`, `data_fingerprint`; artifact `config/pipeline.json` |
| Data quality | Data contract enforced before training and on every request | Training fails with the list of violations; API returns 422 |
| Independent validation | Gate scores candidate and champion on the same golden set | `evaluation/gate_report.json`; version tags `gate.*` |
| Change approval | Promotion runs only after a reviewer approves the `model-approval` environment | Version tags `approved_by`, `approved_at`; Actions approval history |
| Segregation of duties | `mlops promote --segregation-of-duties` refuses approval by the trainer | `trained_by` vs `approved_by` |
| Ongoing monitoring | PSI drift job; latency and error-rate dashboards | `drift_report.md`; Grafana |
| Issue management | Rollback swaps aliases and records who did it | Version tags `rolled_back_by`, `rolled_back_at` |
| Documentation | A model card is rendered from registry metadata for every release | `model_card.md` on the run and in the workflow summary |

## Release checklist

1. Continuous training run is green and the gate report shows every check passing.
2. Model card reviewed: lineage complete, segment metrics acceptable, limitations current.
3. Approver (not the trainer) approves the `model-approval` environment.
4. After rollout, the Grafana "Model version in service" panel shows the new version and
   the error ratio and latency stay within budget for 30 minutes.
