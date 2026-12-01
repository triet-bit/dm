# Plan03 — READY_TO_RUN

33 remaining fits:6 K-means +27 GMM; two production pilot checkpoints verified.
Execution manifest: artifacts/single/plan03a/run/plan03_execution_manifest.json.
Benchmark and limits: PLAN03_PREFLIGHT_REPORT.md. No full grid run in Plan03A.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan03.py --manifest artifacts/single/plan03a/bound/upstream.json --output artifacts/single/plan03a/run --execution-manifest artifacts/single/plan03a/run/plan03_execution_manifest.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan03.py --manifest artifacts/single/plan03a/bound/upstream.json --output artifacts/single/plan03a/run --execution-manifest artifacts/single/plan03a/run/plan03_execution_manifest.json --approve-batch
# After selection under manifest protocol:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan03.py --manifest artifacts/single/plan03a/bound/upstream.json --output artifacts/single/plan03a/run --execution-manifest artifacts/single/plan03a/run/plan03_execution_manifest.json --approve-batch --shortlist artifacts/single/plan03a/run/selection.json
```

Resume with exactly the same command/output; complete checkpoints reuse. Never remove
successful checkpoints. Expected: algorithm_grid.parquet, runs/*.joblib, predictions,
resource_log.csv, covariance/posterior diagnostics, summary, reviewed silhouette and
conditional history/raw-unit discrimination tables, plan04_model_shortlist.json.
Stop on hash/signature/leakage/preprocessing mismatch or RSS>5GiB/time>4h; retain
partial results. No test set, no Plan04 execution. Larger-k runtime is uncertain.
