# Execution ledger: style feature cache and measurement diagnostics

Scope: user authorized the first three experimental phases (cache, W=3/5/10 features,
measurement diagnostics) and distribution diagnostics for the seven new candidates among
the eleven non-recent candidates. No clustering fit or final scaling choice.

- Ruling: work in the existing shared checkout, preserving all pre-existing edits and
  artifacts; do not create branches, commits or a worktree for this local analysis task.
- Ruling: full train cohort for descriptive diagnostics; all customer rows receive
  deterministic prior-only features. Validation/test are not used to choose transformations.
- Ruling: use linear quantile interpolation, explicit in code/config/metadata, as planned.
- Pre-flight: product counts feed customer aggregates; product intersections feed Jaccard;
  all joins use IDs, not file order. Role schema separates 12 candidates from 31 profiling-only.
- Baseline verification: 34 tests passed before changes.
- Tasks 1-2 complete: chunked cache and W features implemented; fixture tests observed RED
  before modules existed, then GREEN. Full export: 206,209 customers, 3,214,874 prior orders,
  32,434,489 item rows; 12 candidates + 31 profiling shares; baseline scaled max error 0.
- Task 3 implemented: train-only descriptive summaries, common eligible>=10 cohort,
  pooled windows 3/5/10, internal recorded spans, structural equality and delete-one change.
  Descriptive formula tests observed RED then GREEN. No inference tests or clustering fits.
- Numeric QA: reproduced a mathematically zero OLS slope returning -7.8e-18 and an all-daytime
  share returning 1.0000000000000002. Added failing regressions, then changed OLS to integer
  sufficient statistics and daytime share to integer count / n_orders. Both GREEN; full cache
  rebuilt in 60.44 seconds with baseline max error still 0. No clipping or imputation.
- Distribution diagnostics: all 11 non-recent candidates summarized; only seven new scalar
  distributions drawn. Three transforms are exploratory, no scaler/baseline changes.
- Factual report/log updated: section 25, Figures 35-38, links to full CSV/manifest/IDs.
- Fresh final review: gpt-6.2-astra, read-only. It independently verified current complete
  IDs/grid, hashes, W lengths, W5 scalar equality and train IDs. No critical findings.
- Review fix pass: non-dyadic float32 mean serialized with shortened decimals; preserve its
  exact value by widening before writing and validate baseline after reading persisted CSV.
  Added RED round-trip test, now GREEN. Expanded schema for all candidate units/definitions,
  profile dtypes/ID roles; added RED schema test, now GREEN. Added internal capped-gap counts
  and split to window output; count regression RED then GREEN.
- Final: Ruling: re-grade both suggested minor validation gaps as important for cache reuse:
  incomplete manifest inventory/status and incomplete user×W grids could silently pass.
  Added RED tests, reject these cases explicitly, now GREEN. All current data were already
  complete; costs of accepting invalid future files motivated fixing these now.
- QA fix: Matplotlib rasterized the colorbar gradient by default; disable that behavior to
  retain a wholly vector master, without changing plot data.
- Review exclusions accepted: future model/scaler/W selection is outside current scope;
  unrelated earlier edits/conflict markers are preserved.
- Complete: final full build 206,209 customers, persisted baseline max absolute error 0.
  Window table contains complete unique IDs×W, split and internal capped-gap counts.
  All manifests/output hashes verified, domains/profile sums/counts checked independently.
- Complete: all four PDFs rendered at 150 dpi and visually inspected at 183 mm width;
  embedded DejaVu Sans, no embedded raster images, all PNGs 300 dpi. Final colorbar edge
  rendering corrected in source and regenerated; no manual edits to figure artifacts.
- Final verification: full suite 54 passed; Ruff and compileall succeeded. All review
  findings fixed in one pass; no deferred minors. Report/log updated with final run times.
- Current authorized scope complete. Future model fits, stability protocol and final
  preprocessing/window decisions remain outside this completed measurement task.
