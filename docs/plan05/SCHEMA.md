# Plan 05 input/output schema

Spec: `docs/plans/plan05_business_validation_final_evaluation.md`.
This file documents the interfaces consumed by `src/run_plan05.py`. All example
values are placeholders, not measured results. The runtime validates the fields
listed here; there is no separate JSON Schema file to drift out of sync.

## 1. Paths and ownership

- Every relative path in the experiment JSON resolves next to that JSON file.
- Inputs are read-only. Plan 05 writes only to the `--output` directory passed on
  the command line (for example `artifacts/compact/plan05/<run>/validation`).
- Output must not be an ancestor or descendant of an input, and the test output
  must be separate from the validation output.
- The upstream manifest and shortlist must already be published `complete` and
  `approved: true`. Plan 05 never fits, refits, or edits upstream artifacts.

## 2. Upstream manifest (read by `compact_models.load_bundle`)

`upstream_manifest` must point to an approved compact manifest with:

| Field | Requirement |
|---|---|
| `status` | `complete` |
| `approved` | `true` |
| `source_hash` | dataset/protocol identity |
| `train_path`, `validation_path` | aggregate tables with unique `user_id` |
| `sample_ids_path`, `scoring_sample_size` | fixed validation scoring sample |
| `history_column` | raw order-count column present in both split tables |
| `representations` | exactly one frozen representation; `baseline` is descriptive metadata and does not identify a finalist |
| `split_hashes` (optional) | canonical ordered-ID hashes; verified when present |

Each representation supplies ordered `features`, matching `weights`, optional
`transforms` (`identity`, `log1p`, `signed_log1p`) and optional `pca`
(`{"n_components": ..., "svd_solver": "full"}`). Feature names, weights,
transforms and PCA come from this manifest; Plan 05 never hardcodes them.

## 3. Plan 04 finalist shortlist

`shortlist` must be `status: complete`, `approved: true` and contain 1..3
distinct models. See `docs/plan05/shortlist.example.json`:

```json
{
  "status": "complete",
  "approved": true,
  "models": [{
    "model_id": "<stable model id>",
    "rep_id": "<upstream representation id>",
    "config": {"algorithm": "kmeans|gmm", "k": 4, "covariance_type": "diag", "seed": 42},
    "run_path": "<relative path to frozen joblib>",
    "fit_key": "<optional canonical fit key>",
    "rationale": "<optional validation-only rationale>",
    "caveats": ["<optional>"]
  }]
}
```

All shortlisted models must use the single upstream-selected
representation. A finalist is not designated as a scoring baseline. `run_path` is relative to the shortlist file. Each frozen
checkpoint must match the compact checkpoint format, its declared `fit_key`, the
upstream representation specification, and the exact train/validation IDs.

## 4. Experiment JSON (`docs/plan05/experiment.example.json`)

| Field | Requirement |
|---|---|
| `schema_version` | exactly `1` |
| `upstream_manifest`, `shortlist` | relative paths described above |
| `profiles.validation_path` | raw validation aggregate table indexed by `user_id` |
| `profiles.prior_shares_path` | optional supplementary prior share table |
| `profiles.scalar_columns` | raw scalar features, in upstream order |
| `profiles.context_columns` | optional raw context features |
| `profiles.history_column` | history/order-count column used for cohorts |
| `profiles.timing_columns` | optional per-user hour/day shares; auto-discovered from `prior_shares_path` |
| `profiles.category_columns` | optional per-user department/aisle shares; auto-discovered from `prior_shares_path` |
| `profiles.units` | optional raw units per feature |
| `profiles.pooled_denominators` | optional; auto-filled for discovered share columns |
| `sources.validation` | scoped `orders`, `prior_items`, `final_items`, `products` tables |
| `evidence_tables` | optional map of name to upstream CSV (for example Plan 03 BSS) |
| `bootstrap` | must equal `{"replicates": 500, "seed": 5100}` |
| `test_spec` | metadata-only locked test contract, see below |

`profiles.scalar_columns` and `profiles.context_columns` must use names from the
upstream schema; do not guess. Timing/category share columns may be supplied
directly or discovered from `prior_shares_path`. Supplementary shares must be
disjoint from upstream raw columns.

The raw validation table must contain exactly the authorized validation IDs.
Missing scalar values stay missing; there is no imputation. Hour/day shares and
category shares must lie in `[0, 1]`.

For the official Single H2 binding, internal metrics are scored in the candidate's
frozen native H2 geometry and are named `*_native_H2`. Historical R0/R1 references
are not implied by the H2 binding and are not recomputed by Plan05. Do not relabel
H2 scores as R0.

## 5. Locked test specification (`test_spec`)

`test_spec` is validated as metadata before any test file is opened. It must
contain:

| Field | Requirement |
|---|---|
| `locked` | `true` |
| `features_path` | frozen test feature table (used only for prediction IDs/features) |
| `profiles_path` | raw test profile table |
| `prior_shares_path` | required when validation has supplementary prior shares, and must be a distinct table |
| `ids_hash` | SHA256 of the ordered test `user_id` list |
| `sources` | `orders_path`, `prior_items_path`, `final_items_path`, `products_path` |
| `file_hashes` | SHA256 for every path above, including `prior_shares_path` |

`run_final_test` verifies every listed checksum before reading test content, then
checks that the test IDs are unique, match `ids_hash`, and do not overlap
train/validation. A separate claim file at
`<validation_output>/test_access_claim.json` enforces one test execution.

## 6. Lock selection (`docs/plan05/selection.example.json`)

`lock` reads the completed validation manifest and a selection file:

```json
{
  "model_ids": ["<selected final model>"],
  "rationale": "<validation-only rationale>",
  "cluster_names": {"<model_id>": {"0": "<observed name>", "1": "<observed name>"}},
  "test_approved": true,
  "approved_by": "<named reviewer>",
  "approved_at": "2026-11-29T12:00:00+07:00"
}
```

`model_ids` contains exactly one validated model and must
be a subset of the validation models. `cluster_names` must cover exactly the
selected model IDs and every frozen cluster ID. The approval timestamp must be
ISO 8601 with a timezone. The resulting `final_lock.json` is immutable and binds
the full validation manifest by hash.

## 7. Validation output

Per model under `model_<digest>/`: `customer_profiles.csv`,
`conditional_profiles.csv`, `cluster_sizes.csv`, `standardized_profiles.csv`,
`profile_effects.csv`, `cluster_profile_cards.md`, `future_*.csv`,
`labels.csv`, `internal_metrics.csv`, `silhouette_samples_native.csv`,
`silhouette_samples_R0.csv`, `profile_selection_bias.csv`, `pooled_shares.csv`,
`resource_log.csv`, `fig_plan05_profiles.{pdf,png,json}`, `checkpoint.json`.

Collected at the output root: `plan05_manifest.json`,
`future_cohort_manifest.json`, `customer_profiles.{csv,parquet}`,
`conditional_profiles.csv`, `cluster_sizes.csv`, `standardized_profiles.csv`,
`profile_effects.csv`, `internal_metrics.csv`, `resource_log.csv`,
`profile_selection_bias.csv`, `pooled_shares.csv`, `cluster_profile_cards.md`,
`future_*.csv` plus aliases (`future_outcomes_by_cluster.csv`,
`future_behavior_metrics.csv`, `future_conditional_metrics.csv`,
`cohort_eligibility.csv`), `validation_metrics.csv`, `decision_table.csv`,
`upstream_*.csv`, and `summary.md`.

## 8. Final test output

Same table layout as validation plus `final_test_metrics.csv`,
`test_profiles.csv`, and a copy of `validation_metrics.csv` for comparison.
`plan05_manifest.json` has `phase: test`, recomputed test artifact hashes, the
test source checksums in `test_files`, validation dependency identity in
`dependency_input_hash`/`dependency_files`, and validation provenance under
`validation_provenance`. Validation checksums are never relabelled as test
checksums.

## 9. Test-once policy

The claim is created with exclusive create semantics before any test file is
read. A successful run rewrites it with `status: complete` and the output path.
An interrupted or failed run leaves `status: claimed`; a rerun is refused by the
exclusive claim. Recovery requires explicit manual audit: do not delete the
claim or rerun silently. If any test outcome was observed, treat the test as
viewed and document it; a fresh held-out set is required for confirmatory use.
