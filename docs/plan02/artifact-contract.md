# Plan 02 artifact contract v1

Production output ownership: `artifacts/compact/plan02/<run>/` and
`artifacts/compact/plan02/inputs/<run>/`. All Plan01/01B sources are read-only.
The adapter consumes already transformed/scaled/weighted native matrices. It
never reconstructs history adjustment, fits preprocessing, or chooses features.
Names, ordered columns, transforms, scaler state/provenance and weights come
from the approved upstream publication. Missing/nonfinite values are rejected.

## Input recipe

Use `src/prepare_plan02_inputs.py --recipe <file> --output <new-input-dir>`.
Relative source paths resolve beside the recipe. Every descriptor has
`{"path":"...", "sha256":"<64 hex characters>"}`. CSV source files are not
modified. NPY source matrices are loaded read-only. No source directory is used
for output. Recipe top-level fields:

```json
{
  "schema_version": 1,
  "status": "complete",
  "approved": true,
  "prior_only": true,
  "fit_scope": "inner_fit",
  "eval_scope": "inner_screen",
  "resources": {"approved": true, "memory_quota_bytes": 17179869184},
  "fit_ids": {"path": "fit_context.csv", "sha256": "<digest>"},
  "eval_ids": {"path": "screen_context.csv", "sha256": "<digest>"},
  "metric_ids": {"path": "screen_sample_ids.csv", "sha256": "<digest>"},
  "representations": [{
    "id": "upstream_selected_id",
    "baseline": true,
    "columns": ["ordered_name_from_upstream"],
    "column_indices": [0],
    "rationale": "Approved upstream selection evidence/run IDs",
    "pipeline": {
      "transform": {"specification": "upstream locked transform"},
      "scaler": {"state_sha256": "<digest>", "fit_scope": "inner_fit"},
      "weights": [1.0],
      "fit_ids_sha256": "<canonical ordered ID list digest>",
      "source_sha256": "<upstream feature dataset digest>"
    },
    "matrix": {
      "fit": {"path": "native_fit.npy", "sha256": "<digest>"},
      "eval": {"path": "native_screen.npy", "sha256": "<digest>"}
    }
  }]
}
```

This illustrates fields, not a real baseline definition. Production baseline is
the approved upstream Full12 W0, with its actual twelve columns and unit weights.
Do not use this one-column illustration as a production recipe. Other names and
dimensions are unrestricted. `column_indices` is optional and only selects
already weighted columns; it does not change their values. Maximum three input
representations, exactly one baseline. Input fit/eval IDs must be disjoint and
identical in order across representations. `fit_scope=train` and
`eval_scope=validation` are also accepted; test scopes are rejected.

`fit_context.csv`/`screen_context.csv` have `user_id` (unique integer) and
`n_orders` (finite, nonnegative). Metric CSV has `user_id`, the locked upstream
5,000 screen/validation IDs in scoring order. There must be enough rows for
5,000 fit / 2,000 screen samples, 1,500 VAT and m=250 Hopkins. The ID digest is
`instacart_mining.evaluation.plan02_runner.digest(ids.tolist())`, which is SHA256
of sorted-key compact JSON, preserving list order. It is distinct from CSV file
SHA256. Pipeline metadata must describe the actual fitted transform/scaler and
history adjustment, including any upstream model specification; the adapter
requires provenance rather than guessing an upstream representation name.

R0 defaults to baseline geometry. Optional `references.R1` in the recipe has
`eval` (NPY descriptor), optional `fit`, optional `column_indices`, `pipeline`
with the same fit ID/source hashes and complete locked W4 weighting provenance,
and `rationale`. R0 supplied explicitly must equal baseline exactly. No R1 is
invented when it was not locked upstream; scores and report record its absence.
Publication approval attests that the baseline is Full12 W0 and R1, when
provided, is the locked Full12 W4 under the same fit protocol.

## Native archive input

The adapter publishes `upstream.json` last, after validating all payloads.
It has the same top-level protocol/provenance fields, plus:

- `representations[].matrix`: descriptor for native NPZ.
- Each NPZ: `fit` float64-compatible n×D; `eval` m×D; integer `fit_ids`,
  `eval_ids`; aligned `fit_n_orders`, `eval_n_orders`; integer
  `score_positions` into eval rows.
- `references.R0/R1`: NPZ descriptor with `eval` and `eval_ids`. R1 descriptor
  additionally records `fit_ids_sha256`, `source_sha256`.
- Archives containing test arrays are rejected. No pickle loading.
- `status=complete`, `approved=true`, `prior_only=true` are mandatory.

Directly provide an upstream JSON conforming to this contract when NPZ archives
are already available. Production manifests must omit `toy` or set it false.

## Exact Plan01 reuse

The normalized model key binds dataset/fit geometry hash, ordered columns,
ordered fit IDs, transform/scaler/weight/PCA provenance, exact K-means parameters,
seed42 and NumPy/sklearn versions. Scoring sample changes do not alter this fit
key. Native matrix archive packaging and eval hashes are excluded from the fit
key when numerical fit hash is available.

Optional `representations[].reuse` maps string k (2..8) to a descriptor containing
`path`, `sha256`, `model_key`. The descriptor targets an exported NPZ with
`centers` (k×D), `fit_labels`, `eval_labels`, `fit_ids`, `eval_ids`. Export only
models whose original canonical protocol is fully compatible, preserving its
source run ID/canonical key in pipeline provenance. The adapter copies verified
archives into its private directory and the runner validates matching normalized
keys, ordered IDs and nearest-center replay. A declared incompatible reuse
raises an error; it never silently refits. Absent reuse is counted as a new fit.
Use `load_inputs(manifest)[1][rep_id]['geometry']` and `model_key(geometry,k)` to
compute the normalized key. This is an interoperability key; the original P01
key/provenance must remain available, not relabeled as the normalized key.

## Stage outputs

| Artifact | Schema / meaning |
|---|---|
| `binding.json` | immutable upstream hash, code hashes, versions, settings, toy flag |
| `preflight.json` | source validation, sample gate, verified reuse count, fit ceiling |
| `representation_registry.json` | candidates, native geometry, parent/PCA basis, fit/eval scope, q90, variance, BSS by k, history correlation |
| `pca_metrics.csv` | representation, k, model_key, status/error/warnings, inertia, native/R0/R1 silhouette+DB, counts, history eta², paired ARI, dimension, payloads |
| `pca_loadings.csv` | representation, pc (1-based), feature, loading |
| `final_lock.json` | approved immutable B2 decision, registry digest, <=3 IDs including baseline, rationale |
| `hopkins.csv` | representation, seed, H, D, m, reference n, sampled IDs, duplicates/ties, status/reason |
| `vat_ivat/*.npz` | one seed per final rep: ordered IDs, float64 VAT and minimax iVAT matrices |
| `figures/` | PDF + 300dpi PNG + source/protocol JSON for VAT/PCA/null/Gap |
| `null_runs.parquet` | representation, kind real/U/G, replicate, k, model_key, inertia, silhouette, counts, status/error/warnings, null rank/stream metadata, payload references |
| `null_summary.csv` | per rep/null max over k, real max/k, null median/IQR/range, valid B, exploratory tail, resolution, effect, replicate details |
| `gap_curve.csv` | rep, k, Gap, s_k(ddof=1), B, valid status/reason, selected_k and boundary/one_se/undefined |
| `resource_log.csv` | job, stage, seconds, peak RSS KiB, status, reuse |
| `fit_accounting.json` | actual new/reused/failed clustering attempts; PCA excluded |
| `batch_budget.json` | remaining sample fits after final lock; before lock exact total is unset |
| `pilot_summary.json` | measured null fits/time/RSS and fit-only projected cost, binding hash |
| `report_fragment.md` | compact factual table and figure fragment for report owner |
| `tendency_summary.md` | detailed factual evidence and missing/undefined artifacts |
| `plan03_representation_shortlist.json` | complete/partial, selected IDs, registry descriptor, upstream descriptor, scopes, caveats, toy flag |
| `plan02_manifest.json` | atomic complete/partial inventory SHA256; no shared registry writes |

Nested list/dictionary fields in CSV/Parquet are strict JSON strings. Undefined
numbers are null/blank, with status/reason retained. `complete` denotes the full
scheduled artifact ledger, not that every metric was defined or every fit
succeeded. Inspect failed statuses before downstream model selection. Synthetic
outputs always carry `toy=true` and are not production evidence.

## Resume / ownership

Each model fit and scoring job has a separate atomic checkpoint. Scoring failure
does not refit the completed model. Failed fits stay recorded, with no hidden
retry. Changed input/code/version/settings require a new output run directory.
Gap reads the existing U inertia ledger and never fits another model. The output
writer lock and Plan02 host batch lock reject concurrent Plan02 writers. Other
sessions do not necessarily honor that lock: the coordinator must grant exclusive
host resources and confirm Plan01B is idle before using `--authorize-batch`.
After a killed process, inspect PID and output integrity before manually removing
stale `.writer.lock` / `.host-batch.lock`; no lock is automatically stolen.
