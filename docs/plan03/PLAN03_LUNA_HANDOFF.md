# Copyable Plan03B execution prompt

You execute Plan03B only. Plan03A production binding and two pilots are complete.
Do not repeat full preflight, importer, feature preparation, or pilots. Read only
PLAN03_READY_TO_RUN.md, PLAN03_PREFLIGHT_REPORT.md and locked execution manifest
artifacts/single/plan03a/run/plan03_execution_manifest.json for execution context.
Official upstream: artifacts/compact/plan02/h2_verified_v2_publication2/plan03_representation_shortlist.json.
Only native H2 W0 ordered9, log1p mean_basket/basket_iqr/expected_distinct_3_orders,
frozen official-train StandardScaler, no PCA. Train144346, validation30931, fixed
metric5000 IDs. Behavioral segmentation; natural clusters not established.
No Full12/S3/S4/H1 fitting, feature search, weighting, other algorithms or test access.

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

First run the non-approve command to verify frozen manifest hashes and see remaining
fits; then run approved command. Manifest35 jobs includes2 PILOT_COMPLETED and33
FIT_REQUIRED. No NPZ conversion. Reuse pilot checkpoint hashes and exact normalized
keys. Record every failure, warning, convergence and runtime; do not hide failures
or silently retry with changed parameters. Internal n_init is not extra grid fits.

Compute H2 Silhouette/DB, full-validation sizes/min share/history eta2(log1p n_orders),
GMM train AIC/BIC, validation likelihood and convergence. Selection policy is frozen
in manifest: eligibility first, Pareto then declared tie-breaking. At most one
K-means and one eligible GMM; do not force k2 due to Gap. No finalist selection
was made in Plan03A. Write selection.json approved=true with models entries containing
model_id/rationale/caveats, then run shortlist command above (checkpoint reuse).
Diagnostics: cluster silhouette distribution/negative share/nearest-other overlap,
GMM posterior entropy/max probability/covariance, conditional n_orders profiling,
raw-unit profiles and discrimination. Profiling on input is descriptive, not external
business validation. No cluster-specific association mining.

Publish checkpoints, predictions, metrics, diagnostics, runtime and Plan04 shortlist.
Write factual docs/report.md + matching docs/execution-log.md; interpretations in
docs/report_new.md. Main narrative2–3 pages: question, methods, results, limitations,
selection decision; grids/seed details in appendix. No invented metrics.
Preserve Plan02 artifacts and provenance limitation (missing historic bridge bytes).
Do not refactor or expand scope. Routine small technical fixes allowed; rebind code
as a new version if needed rather than bypass checksum gate. On leakage/signature/
preprocessing/methodology mismatch stop with blocker report for stronger reasoning
model. Monitor resources and stop before ceilings. Stop after Plan03; do not run04.
