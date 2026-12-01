# Plan03A — READY_TO_RUN

Native H2 production bound; two pilot fits completed,33 grid fits remain.
See docs/plan03/PLAN03_READY_TO_RUN.md and PLAN03_LUNA_HANDOFF.md.
No Plan03B grid or test access in Plan03A. The historical notes below are superseded
for Plan03 by the locked execution manifest.

# Plan03–05 — READY_FOR_UPSTREAM_BINDING

Implementation and synthetic integration are complete for the deadline scope.
No production batch or real test evaluation has run. Plan02 files are read-only.
The bound publication must select exactly one H2 or H2-PCA90 representation with
full train/validation scope. Inner-fit publications are rejected rather than silently
reusing preprocessing on a different cohort.

## Contract and dependencies

Plan02 `plan03_representation_shortlist.json`: complete, test_access=false,
fit_scope=train, eval_scope=validation; exactly one representation_specs entry.
Native origin=P0; projected origin=PCA90 with dimension and pca_basis descriptor.
`upstream_manifest` and optional `registry` descriptors contain path + SHA256.
The upstream H2 entry contains ordered nine columns, matrix NPZ descriptor and
pipeline scaler descriptor/source_sha256. NPZ: fit/eval matrices, ordered
fit_ids/eval_ids and score_positions. Scaler is trusted local StandardScaler joblib;
PCA basis NPZ contains components and mean. Only trusted local publications may be
unpickled. Input checksum failure is fatal, never a reason to fit corrupted data.

Raw train/validation Parquet or CSV: user_id, all nine H2 columns, n_orders;
optional split must agree. IDs must match matrices exactly in order, be unique and
disjoint. Native matrix replay is checked before PCA replay, preserving scaler
and PCA state with no double transform or preprocessing refit. No feature selection.

Importer writes isolated upstream.json, train/validation/sample Parquet and binding
hashes. Frozen state is JSON numeric arrays in the representation specification.
Local checkpoints bind source, exact ordered values/IDs, preprocessing state,
estimator parameters and Python/NumPy/sklearn versions. Class and estimator
parameters are checked on load. Resume validates checksums/binding, not names.

Safe fallback: Plan02 NPZ centers are not converted into estimators. Fresh K-means
fits (at most seven) are explicitly permitted. Exact downstream checkpoints reuse
normally; malformed local checkpoints fail closed. No S4 or historical baseline reuse.

## Execution commands

Run from repository root; replace uppercase paths with published inputs. New output
folders must be outside upstream folders. Set OMP_NUM_THREADS=1 and
OPENBLAS_NUM_THREADS=1 for bounded CPU use.

```bash
.venv/bin/python src/import_plan02_publication.py --publication PLAN02_PUBLICATION --raw-train RAW_TRAIN --raw-validation RAW_VALIDATION --output artifacts/single/bound
.venv/bin/python src/run_plan03.py --manifest artifacts/single/bound/upstream.json --output artifacts/single/plan03
.venv/bin/python src/run_plan03.py --manifest artifacts/single/bound/upstream.json --output artifacts/single/plan03 --approve-batch
# Review grid; create approved shortlist JSON with model_id/rationale/caveats.
.venv/bin/python src/run_plan03.py --manifest artifacts/single/bound/upstream.json --output artifacts/single/plan03 --approve-batch --shortlist REVIEWED_PLAN03_SELECTION
.venv/bin/python src/prepare_h2_history.py --orders SCOPED_VALIDATION_PRIOR_ORDERS.parquet --items SCOPED_VALIDATION_PRIOR_ITEMS.parquet --source-hash SOURCE_HASH --representation SELECTED_REP_ID --output artifacts/single/history
.venv/bin/python src/run_plan04.py --manifest artifacts/single/bound/upstream.json --shortlist artifacts/single/plan03/plan04_model_shortlist.json --history-manifest artifacts/single/history/manifest.json --output artifacts/single/plan04
.venv/bin/python src/run_plan04.py --manifest artifacts/single/bound/upstream.json --shortlist artifacts/single/plan03/plan04_model_shortlist.json --history-manifest artifacts/single/history/manifest.json --output artifacts/single/plan04 --execute-approved-batch
# Review finalist shortlist; mark complete/approved after evidence review.
.venv/bin/python src/run_plan05.py prepare-inputs --ids AUTHORIZED_VALIDATION_IDS --orders ORDERS --prior-items PRIOR_ITEMS --final-items TRAIN_FINAL_ITEMS --products PRODUCTS --output artifacts/single/plan05/inputs --split validation
.venv/bin/python src/run_plan05.py preflight --manifest PLAN05_EXPERIMENT
.venv/bin/python src/run_plan05.py validation --manifest PLAN05_EXPERIMENT --output artifacts/single/plan05/validation --execute-approved-batch
.venv/bin/python src/run_plan05.py lock --validation-output artifacts/single/plan05/validation --selection SINGLE_MODEL_SELECTION
```

Plan05 experiment/schema: docs/plan05/SCHEMA.md and *.example.json. Profiles use
raw authorized aggregate tables, separately from scoped next-order outcomes. The
runner exports customer_profiles.parquet, future behavior/cohort/bootstrap tables,
factual summary and immutable single-model lock. No cluster-specific rule mining.
Lock metadata may bind future test artifacts; these commands never evaluate test.

## Fit budget and reuse

Fresh publication: Plan03 35 clustering fits = seven K-means + 28 GMM.
Plan04 seven new fits per shortlisted configuration, at most 21; seed42 reused.
Plan05 zero. Total ceiling 56; one finalist requires 42 total. Successful local
checkpoint resume requires zero new fits. Actual remaining count is printed by
Plan03/04 preflight after binding. No production-compatible checkpoints claimed yet.
No separate hyperparameter sensitivity fit grid.

## Verification and remaining conditions

Synthetic workflow tests cover both H2 and H2-PCA90 publication imports, 35-model
grids, exact checkpoint resume, selection diagnostics, initialization/resampling,
frozen history prediction, future outcome validation, repeat validation and final lock.
Independent scalar oracle verifies all nine prefix formulas; separate tests cover
cache checksum corruption, missing data/scope gates and prior-only input protection.

Remaining production conditions only:
- Complete full-train Plan02 publication selecting one representation and matching raw tables.
- Scoped validation prior metadata/items (including first-order gap) and at least 20
  eligible C20 users for production raw cache verification gate.
- Authorized profiles/next-order sources and reviewed model shortlists/selection.
- Binding/preflight and minimal production benchmark before READY_TO_RUN.

Runtime: synthetic timings are validation evidence only. Production estimate is
not available until binding and a minimal fit/scoring benchmark; no fabricated estimate.
Dependency versions are pinned in requirements.lock.txt; requirements-dev.txt supplies
pytest/Ruff. No new dependency or service was introduced.

## Changed implementation and verification files

- src/import_plan02_publication.py
- src/instacart_mining/evaluation/plan02_bridge.py
- src/instacart_mining/evaluation/compact_models.py
- src/run_plan03.py
- src/instacart_mining/evaluation/plan04_stability.py
- src/instacart_mining/evaluation/plan05_runner.py
- src/instacart_mining/evaluation/plan05_publication.py (single-model lock, preceding step)
- src/instacart_mining/features/h2_prefix.py
- src/prepare_h2_history.py
- tests/test_single_representation_workflow.py
- tests/test_plan02_bridge.py
- tests/test_h2_prefix.py
- tests/test_h2_history_cache.py
- tests/test_plan05_publication.py (single-model lock, preceding step)

Documentation/config: three docs/plans/plan03–05 files, docs/plan05/SCHEMA.md,
selection/shortlist/experiment examples, docs/plan05/READY_TO_RUN.md,
READY_TO_RUN.md, this status and config/plan03_05_dependencies.json.

Reusable artifacts: exact local Plan03 model checkpoints (seed42 also reused by
Plan04), exact Plan04 initialization/resampling checkpoints, checksummed H2 prefix
cache, Plan05 scoped source preparation and completed validation checkpoints.
Published NPZ centers are not counted as reusable estimator checkpoints.

Final verification checkpoint: full suite **275 passed in 31.12 s**; Ruff
`All checks passed!`; `compileall -q src` exited 0. Timings are synthetic test
runtime, not production estimates. Plan03 additionally publishes
`conditional_history_profiles.csv` with count/mean/median by history cohort and
cluster for shortlisted models; the final targeted workflow regression validates
this scoring path.
