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
