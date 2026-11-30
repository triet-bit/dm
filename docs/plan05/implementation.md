# Plan 05 implementation

Spec: `docs/plans/plan05_business_validation_final_evaluation.md`.
Authorized execution: Parallel Implementation, Dependency-gated Execution.
Only new Plan05 files; existing uncommitted upstream modules read-only.

- [x] Pure dynamic raw profiling, conditional history/common support, profile cards; synthetic tests.
- [x] Strict authorized-user prior/final joins, eligibility, fixed-user bootstrap and effects; synthetic tests.
- [x] Manifest adapter reuses compact runner canonical keys/frozen checkpoints; no fits.
- [x] Validation CLI, per-model atomic checkpoints, content-bound resume, factual report.
- [x] Immutable approved final lock; separate once-only test execution and fixed sample.
- [x] Scoped input preparation, schema/example, CLI smoke, regression/lint/compile checks.
- [x] READY_TO_RUN with dependency audit and exact commands.

Review focus: same-user alignment; changed files on resume; incomplete/mismatched upstream;
missing outcomes never imputed; test access prohibited until bound approved lock.

## Completion notes

- Scoped outcome reads: `plan05_runner._outcomes` now filters orders by authorized
  user IDs first, then prior/final item tables by derived order IDs and products by
  needed product IDs through `read_scoped_table`. Unauthorized baskets are never
  loaded into RAM or inspected by outcome validation.
- Cross-artifact identity: `profile_selection_bias.csv` and `pooled_shares.csv`
  both carry the real `model_id`, not the per-model directory name.
- Final test provenance: `run_final_test` recomputes `artifact_hashes` for test
  outputs, records test sources/checksums under `test_files`, and keeps validation
  provenance separately under `validation_provenance`. Validation checksums are
  never presented as test checksums.
- Test gate ordering: lock schema/integrity, test-spec metadata, prior-share
  binding and destination validity are checked before the one-shot claim and
  before any test file is read. Invalid destinations do not consume the claim.
- Prior-share gate: when validation has supplementary prior shares, the test must
  supply its own distinct, checksum-bound table; there is no fallback to
  validation shares.
- Test-once: `<validation_output>/test_access_claim.json` is created exclusively
  before test reads. Interrupted claims require manual audit; see
  `docs/plan05/READY_TO_RUN.md` and `docs/plan05/SCHEMA.md`.
- Schema/interface: `docs/plan05/SCHEMA.md`, `docs/plan05/experiment.example.json`,
  `docs/plan05/shortlist.example.json` and `docs/plan05/selection.example.json`
  document the runtime-validated contract. No separate JSON Schema file was
  added, so there is no second schema to drift from runtime checks.
- No batch, real-data join, real test access, or new clustering fit was executed.
  All fixture fits use synthetic data only.
