# Runbook: roll back a model

**Use when** error ratio, latency or the score distribution changes sharply after a
promotion, or the business escalates a decision-quality issue. **Target:** service on the
previous model within 10 minutes.

1. **Confirm.** Grafana, "Credit default scoring": check *Model version in service*,
   *Error ratio* and *Predicted default probability*. Note the time and version.
2. **Roll back the registry** (swaps `champion` and `previous-champion`, records you):
   ```bash
   uv run mlops rollback --approver "<your-login>"
   ```
3. **Roll the pods** so they re-resolve `@champion`:
   - GitOps: bump `mlops-platform.io/model-revision` in the scoring Deployment and merge.
   - Emergency: `kubectl -n ml-platform rollout restart deploy/scoring`
4. **Verify.** `GET /v1/model` returns the previous version on every pod, and metrics
   recover within 2 to 3 scrape intervals.
5. **Follow up.** Open an incident record. The rolled-back version keeps its
   `rolled_back_by` and `rolled_back_at` tags; it can only return through a new gate run.

Running `mlops rollback` twice restores the original champion (the aliases swap back).
