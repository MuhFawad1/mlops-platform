# Runbook: drift alert

**Signal:** the drift job exits with code 2 (two or more features with PSI above 0.25).

1. **Read the report** (`drift_report.md`): which features moved, and by how much.
2. **Rule out a data bug first.** Most "drift" is an upstream change: a unit switch
   (monthly vs annual income), a new default value, a renamed category, a broken join.
   Compare the feature pipeline's recent deploys with the drift start time.
   - If it is a bug: fix it upstream and do **not** retrain on the corrupted window.
3. **Genuine population shift** (a new marketing channel, a macro change):
   - Trigger *Continuous training* (`workflow_dispatch`). The gate still compares the new
     candidate with the champion on the golden set.
   - If the golden set no longer represents the population, refresh it as a separate,
     reviewed change and note it in the model card.
4. **Tell model risk** when a shift affects a regulated decision, even if retraining
   passes the gate. Record the drift report with the next model card.
