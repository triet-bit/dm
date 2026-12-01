# Copyable Luna prompt — Plan04B only

Plan04A READY_TO_RUN. Execute stability only, stop before Plan05. Do not repeat repository
audit, history construction, checkpoint conversion or pilots. Read the execution manifest
and PLAN04_PREFLIGHT_REPORT.md for exact locked hashes/protocol. Native H2 W0 ordered9,
three log1p columns, official train-frozen scaler. No PCA, model search, extra seeds,
feature/weight search, Full12 fits, cluster-specific association mining or test access.
Approved models: KM k2 and GMM tied k2. No automatic preference for either.

# Plan04 — READY_TO_RUN

Execution manifest: artifacts/single/plan04a/run/plan04_execution_manifest.json.
History manifest: artifacts/single/plan04a/history/manifest.json.
12 remaining fits,2 converted confirmation checkpoints reused plus2 seed42 references.
No production stability experiment executed during Plan04A.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan04.py --manifest artifacts/single/plan03a/bound/upstream.json --shortlist artifacts/single/plan03a/run/plan04_model_shortlist.json --history-manifest artifacts/single/plan04a/history/manifest.json --output artifacts/single/plan04a/run --execution-manifest artifacts/single/plan04a/run/plan04_execution_manifest.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan04.py --manifest artifacts/single/plan03a/bound/upstream.json --shortlist artifacts/single/plan03a/run/plan04_model_shortlist.json --history-manifest artifacts/single/plan04a/history/manifest.json --output artifacts/single/plan04a/run --execution-manifest artifacts/single/plan04a/run/plan04_execution_manifest.json --execute-approved-batch
```

First command is a quick frozen hash/dependency check, not cache reconstruction.
Resume: repeat second command with same output; exact checkpoints reuse. Do not modify
upstream/manifest or delete completed fits. Checkpoint mismatch is fatal, never refit to hide it.
Expected outputs: initialization/resampling/pairwise_stability.csv, cluster_matching.csv,
resample_ids.parquet, history_predictions.parquet, history_stability.csv,
history_transitions.csv (includes per-cluster retention/Jaccard), resource_log.csv,
plan04_manifest.json, summary.md and plan05_finalist_shortlist.json pending_review.
Initialization3 seed pairs per model; resampling5 repetitions shared membership; history0 fits.
See preflight report for benchmark/eligibility and limitations.

Verify hashes using first command, check resource availability, then execute second command.
Initialization42/43/44: frozen full-train preprocessing, same validation; KM43/44 already
converted/replayed, seed42 references from Plan03. Fit only GMM tied43/44. Resampling4100–4104:
80% without replacement, same memberships for both candidates, seed42 initialization,
refit preprocessing on subset (do not use full scaler), fixed H2 quality reference. Five fits
per model. History cache contains7608 common C20 users at5/10/20/full; frozen full-train
pipeline and seed42 estimator, no history fitting. Full history is not ground truth.

Use manifest decision protocol. Report all seed pairs ARI/NMI and Hungarian-aligned
cluster Jaccard/retention/sizes; flag GMM minority cluster3652 validation customers.
Report collapse/convergence/warnings, never silently drop failures. History label identity
is fixed; raw transitions plus retention/switch/Jaccard and GMM confidence/entropy by window.
Both technically eligible candidates move to Plan05, with all stability trade-offs. No new
numerical thresholds. If one fails, document evidence/review; if both fail, blocker, no search.
Do not lock final model. Review output shortlist pending_review and explicitly publish complete,
approved only after all required experiments/diagnostics pass. Do not execute Plan05.

Update factual report.md and matching execution-log; analysis in report_new.md. Main text2–3
pages with one summary table; full per-seed/replicate/cluster data in appendix. Separate input
profiling from external future validation (not performed here). Keep negative evidence and
precision/provenance limitations. No invented values. Generate any figures with scripts and
academic rules. No manual figure edits.

Small ordinary bugs may be fixed and resume with documented versioned binding. On leakage,
preprocessing, signature mismatch or methodological issue: stop and publish blocker report
for stronger reasoning review; do not bypass checksum. Stop if RAM/time/disk budgets at risk.
Deliver stability evidence and reviewed finalist shortlist for Plan05, then stop.
