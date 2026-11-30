# FINAL_RESEARCH_COMPLETED

Owner-selected GMM tied k2 seed42, native H2 W0 ordered9, no PCA inference.
Two enforced locks complete; held-out evaluation complete and single-access claim
complete. No reselection, clustering/scaler/PCA refit. Validation artifacts preserved.

Final output: artifacts/single/final_stage_v1/
- final_model_source_lock.json: immutable model/source access authorization.
- final_model_lock.json: official materialized evaluation lock.
- validation_binding/: metadata-only extension plus complete test access claim.
- test_results/plan05_manifest.json and all metrics/profiles/future/cohort/bootstrap tables.
- test_predictions.parquet:30932 users, labels/posteriors/entropy/raw H2/context.
- *_validation_vs_test.csv: same definitions, descriptive comparisons.
- inference_bundle/: official checkpoint, frozen preprocessing, train PCA, code/schema/checksums.
- bundle_qa.json; demo_visualization_validation_sample.parquet (2000 validation users).
- final_publication_manifest.json: checksums of supplemental deliverables.

Test: Silhouette0.26689,DB1.64040,history eta²0.02555,cluster sizes27256/3676.
Observed future baskets19610/30932; no imputation. Core future contrasts maintain
validation directions within n_orders cohorts; next-gap remains uncertain at longer
histories. Minority, history uncertainty, coverage and noncausal limits retained.
No claim of natural clusters/classification accuracy/business intervention effects.

Docs: report.md33, report_new.md final section, execution-log.md.
Inference QA:100 allowed validation users exact predictions/posteriors;3 raw-history
feature equivalence; PCA hash/train geometry verified. Targeted70 tests passed;
Ruff/compileall passed. Final metadata/bundle integrity checks passed.

Demo handoff: FINAL_DEMO_HANDOFF.md. No demo UI built. Do not rerun final evaluation
or use test to select/tune a new model. Earlier BLOCKED status is superseded by the
explicitly approved, implemented two-stage protocol; its audit records are preserved.


## Demo — Streamlit

Giao diện hiện hành: src/streamlit_app.py; docs/demo/README.md. Gradio và UI server cũ đã xóa theo yêu cầu. Không đổi frozen model/scaler/PCA hoặc artifacts nghiên cứu. Demo chỉ dùng validation, chưa deploy online.
