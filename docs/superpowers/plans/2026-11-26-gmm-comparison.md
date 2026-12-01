# GMM comparison implementation plan

**Goal:** Run GMM on the existing customer features and document reproducible comparisons
with K-means in `FINAL.md`, `docs/report.md`, and `docs/execution-log.md`.

**Architecture:** Reuse `artifacts/customer_clustering_features_scaled.csv`, its saved
SHA-256 and the existing customer split. Pure evaluation functions belong in the
package; CLI scripts own file I/O. Matplotlib generates PDF and 300 dpi PNG figures.

**Spec:** `docs/clustering-plan.md`, steps 2–3, and the user's request to run GMM.

## Constraints and choices

- Preserve existing changes and raw CSVs; do not use test customers for selection.
- Train on 144,346 customers; use all validation customers for profiles and likelihood.
- Use the existing 5,000-customer validation sample and seed 42 for partition metrics.
- GMM: components 2–8, covariance full/tied/diag/spherical, five initializations,
  kmeans initialization, max_iter=300, tol=0.001, reg_covar=0.000001.
- Primary comparison: validation Silhouette; supplemental Davies–Bouldin and
  Calinski–Harabasz on the identical sample. BIC/AIC use train only, and apply to GMM.
- Record convergence, timings, component counts, posterior maxima and normalized entropy.
- Select converged candidates only; show both maximum Silhouette and minimum BIC.
- Figures: 89 mm, two meaningful panels per row; methods use blue/orange and
  covariance types use line/marker patterns. PCA is trained on train only.
- Stability resampling and feature ablations remain later work: the sample fraction
  for stability has not been agreed. No final model or test evaluation in this task.

## Tasks

- [x] Add tests for probability summaries, degenerate labels, convergence selection,
  train-only fitting, and shared validation sample. Observe import failure first.
- [x] Implement pure GMM/partition evaluation and the experiment CLI; save complete
  settings, versions, source hashes, metrics and selected diagnostic data.
- [x] Run the grid with limited CPU threads; record per-configuration progress.
- [x] Generate selection curves, common-sample Silhouette/PCA, posterior distributions
  and original-unit profiles. Inspect exports at publication width.
- [x] Record all results and figures in FINAL/report with a corresponding dated log.
- [x] Run full pytest, Ruff and compileall; reconcile saved metrics and artifact links.

## Verification record

- 28/28 GMM configurations converged; 7 K-means references matched.
- 27 pytest tests passed; Ruff and compileall passed.
- A fresh reviewer found no additional correctness issues; author inspected all four figures.
- Existing dirty workspace and raw data preserved; no commits created.
