# Cached Style Clustering and Ablation Implementation Plan

> **For agentic workers:** Use superpowers:executing-plans inline. The user has authorized implementation and all 37 planned fits; no additional handoff approval is needed.

**Goal:** Cache train-fitted preprocessing once, compare K-means/GMM, and run two controlled feature ablations.

**Architecture:** Persist float64 matrices for full12, no_distinct11 and no_concentration10, split IDs, scaler and shared validation distance matrices. The experiment runner only loads cached matrices; checkpoint every model, labels, diagnostics and checksums. Summarize all 37 runs and produce reproducible figures/report/log.

**Tech Stack:** Existing pandas/NumPy/scikit-learn/joblib/Matplotlib, pytest and Ruff; CPU only.

**Spec:** User request in this conversation: include concentration ablation, preprocess and save first, reuse processed data for ablation, run every agreed fit. Prior agreed matrix: 21 grid + 4 initialization repeats + 12 ablation fits.

## Global Constraints

- Local prior-only raw cache; preserve original data and earlier baseline artifacts.
- Full existing train/validation split; test matrices may be prepared but test is never evaluated or selected on in this task.
- log1p: mean_basket, distinct_products, basket_iqr. Signed log1p: basket_size_trend. Others unchanged, then StandardScaler fitted on train only. Equal feature weights.
- A0: 12 features; A1: remove distinct_products; A2: remove hour_concentration/weekday_concentration, retain daytime_order_share. Each removal is relative to A0, not cumulative.
- Grid seed42: k=2..8 for K-means(n_init10,Lloyd,k-means++) and GMM(tied/full,n_init5,init_params=kmeans,max_iter300,tol1e-3,reg_covar1e-6):21 fits.
- Select each algorithm by maximum finite validation Silhouette among converged seed42 full12 models; exact ties prefer smaller k then tied. Record profiles/counts alongside, do not invent post-hoc exclusion thresholds.
- Selected A0 repeats seed43/44:4 fits. Selected k/covariance fixed in A1/A2, seeds42/43/44:12 fits. Total37 outer fits; n_init counts separately.
- Common 5000 validation IDs from existing RandomState42 permutation. Main scores use full12 reference. For A1 compare A0/A1 in common11 reference; for A2 compare A0/A2 in common10 reference. Never rank BIC across different feature spaces.
- Report initialization sensitivity, not resampling stability. ARI measures partition agreement, not correctness. History association is descriptive eta-squared of log1p(n_orders), not an optimization target.
- Cache/checkpoints validate input/config/code/output hashes. Reject stale or corrupt artifacts; no silent recomputation or imputing undefined scores.
- Benchmark authorized grid runs first; ask before full execution if evidence projects >30 minutes. Do not reduce sample size or n_init to fit the budget.
- Report factual numbers/configurations only; update execution log with each report change. Figures PDF vector + PNG300dpi,183mm width, existing palette/fonts.

## Review Focus

1. CSV/NPY precision and ID alignment across all three variants and splits; validation/test never fit scaler.
2. Loading prepared matrices must not invoke scaler/log transformations; profile/context never enter model inputs.
3. All ablations keep selected k/cov/seed and match baseline seed; shared reference scores use identical IDs/distances.
4. Invalid/nonconverged models, missing clusters and undefined scores are recorded; selection excludes nonconverged models explicitly.
5. Resume validates exact output inventory and checksums; run count is37 without duplicate pilot fits or hidden extra seeds.

## Tasks

- [x] 1. RED→GREEN tests for transforms, train-only scaler and subset invariance; export cached arrays/scaler/IDs/distances with hashes.
- [x] 2. RED→GREEN tests for21/37 schedule, deterministic selection, reference metrics and real model fixture; implement checkpointed runner.
- [x] 3. Export actual prepared data; benchmark grid runs, run/resume37 fits under approved time budget, verify each artifact.
- [x] 4. Summaries/profiles/ablation and initialization metrics; two publication figures, update feature guide and factual report/log.
- [x] 5. Full tests/Ruff/compileall, artifact/PDF QA and author review complete. Independent reviewer was attempted but failed before review due provider usage quota; this gate is disclosed as unfulfilled, not replaced by a claim of independent review.

## Execution ledger

- Ruling: continue in the user's existing shared checkout; preserve earlier uncommitted files and do not mutate branches or commits, as in the preceding authorized analysis.
- Ruling: user already authorized the concrete37-run matrix and preprocessing; do not repeat plan approval. Runtime >30-minute rule remains a separate budget gate if benchmark indicates it.
- Preflight: preprocessing feeds cached model matrices and three fixed evaluation references; runner consumes those unchanged. Full12 grid determines frozen k/covariance for both ablations. Existing measurement cache remains source of original-unit profiles.
- Baseline verification:54 tests passed before implementation. New schedule/preprocessing/reference/checkpoint and pairing tests observed RED then GREEN;7 targeted tests passed.
- Prepared actual data:144346 train,30931 validation,30932 test; three float64 variants and three fixed5000-ID reference matrices saved in15.52s. No test evaluation.
- Pilot complete, reused as grid runs: k8 K-means1.18s, GMM tied28.04s, GMM full40.01s fit time. Conservative projected total37 including scoring17.7min; below30-minute approval gate. Full runner started with checkpoints and a runtime gate.
- Execution complete:37/37 fits converged. Selected full12 representatives: K-means k3 (S0.174151), GMM full k2 (S0.161696). Both ablations completed with frozen parameters and three matching seeds.
- Full verification:61 tests passed; Ruff and compileall passed. Independently recomputed saved model predictions for all37, checked saved per-customer scores against each recorded mean, train centering/unit variance, exact cached subset equivalence for all splits, and all analysis hashes.
- Resume verification: all37 Experiment.run calls reused checkpoints with fit_style_run patched to fail if invoked; no refits or transformations occurred.
- Final review: author self-review only after independent reviewer attempt failed due usage quota. Scope/ID alignment/reference comparisons and convergence reviewed; no claim of external review.
- Figures39/40 source-backed,183mm wide, four panels each, embedded fonts, vector PDF and PNG300dpi; actual previews inspected. Guide PDF updated, table layout corrected and re-rendered.
