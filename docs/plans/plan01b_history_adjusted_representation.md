## Single Representation Mode — quyết định hiện hành

Quyết định của chủ dự án thay thế mọi chỉ dẫn giữ Full12 hoặc tối đa ba biểu diễn bên dưới.
Plan02 chỉ nhận H2 W0 theo `config/representation_lock.json`; Plan03–05 chỉ nhận
một biểu diễn: H2 hoặc H2-PCA90 được khóa sau paired comparison. Full12/S3/S4/H1
chỉ là đối chứng lịch sử trong Feature Selection; không fit lại chúng.
R0/R1 được phép dùng như không gian chấm metric read-only, không phải ứng viên.
Không khóa thuật toán hoặc k. Không dùng test trong Plan02.

# Plan 01B — History-adjusted Representation

Status: implementation and synthetic verification; production execution pending.
This is an exploratory extension after completed Plan 01, not an amendment to
locked Tier 2. Do not overwrite any existing Plan 01 artifact, report result or
experimental protocol. No test set, new algorithms, exhaustive feature selection
or global residualization.

## Scientific question and scope

Does replacing three history-sensitive features preserve interpretable shopping
behavior while reducing sensitivity to observed history? Lower correlation or
history eta² is supporting evidence, not proof of independence from history.

Use old Full12 W0 (S1), Representative5 (S3), Adaptive9 W0 (S4) as controls.
H1 removes distinct_products, hour_concentration and weekday_concentration from
S4. H2 replaces those three features and leaves the other six unchanged.

| Representation | Features |
|---|---|
| H1 | mean_gap, gap_iqr, mean_basket, basket_iqr, basket_jaccard_mean, daytime_order_share |
| H2 | mean_gap, gap_iqr, mean_basket, basket_iqr, expected_distinct_3_orders, basket_jaccard_mean, daytime_order_share, hour_pairwise_concentration, weekday_pairwise_concentration |

## Definitions locked for this extension

For n prior orders and d_p distinct orders containing product p:

`expected_distinct_3_orders = sum_p [1 - choose(n-d_p,3)/choose(n,3)]`.

This is exact order-based rarefaction without replacement; no Monte Carlo
sampling. Product quantities and duplicate order-product lines do not increase
d_p. Require n>=3; if an unexpected smaller history appears, stop rather than
impute or silently change the population. At n=3 the result is the full union.
The feature retains genuine basket-size and assortment differences; it does not
remove every relationship with history or behavioral change.

For category counts n_j and n=sum(n_j):

`pairwise_concentration = sum_j n_j*(n_j-1) / [n*(n-1)]`.

Require n>=2. Compute separately for 24 recorded hours and 7 recorded day codes.
It measures the probability that two different observed orders share a category.
The old concentration was max(n_j)/n, so this is also a change of estimand, not
only a finite-sample correction. Under identically distributed independent draws
it estimates sum(p_j²) without the self-pair contribution; serial dependence,
behavioral changes and small-history uncertainty remain possible.

Preserve E3 transforms for retained features: log1p(mean_basket, basket_iqr),
identity for the other four. Prespecify log1p(expected_distinct_3_orders), as the
positive diversity replacement; identity for pairwise concentrations. No scaler
search. StandardScaler learns on the applicable fit IDs only, followed by W0.
No changes to old feature formulas, preprocessing or artifacts.

## Cache audit and feature cost

- Reuse customer_prior_order_features.csv for order ID, customer ID, prior order
  sequence, hour/day and order counts. Verify counts against customer features.
- Reuse raw features for unchanged columns; do not recompute their definitions.
- Reuse the exact C20 customer IDs and prefix5/10/20 old features from the pilot
  truncated_history_features.parquet. Reference prefix20 is not ground truth.
- Existing distinct totals/prefix union counts cannot recover product order
  incidence. A prior-items pass is necessary unless an independently validated
  order-product incidence cache is later found; do not reinterpret an old union
  count as incidence.
- Read only order_id/product_id, one CSV pass, chunks of one million. Filter to
  train/validation prior order IDs. Stage 64 compressed customer partitions in
  /tmp. Aggregate full histories and C20 prefixes from each bounded partition;
  never reread the original prior-items CSV per prefix.
- Main cost is O(prior-item rows) parsing plus partitioned incidence aggregation.
  No production time or peak temporary size has been measured for Plan01B yet.
  Cache completion records parsing/aggregation elapsed time, retained/scanned
  rows, temporary partition size and deterministic brute-force checks.
- Frozen inputs and all Plan01 payload hashes are snapshotted during preflight.
  New output root: artifacts/plan01b_history_adjusted/. Code/source hashes guard
  resume. Preflight is intentionally not run during the code-only handoff.

## Exact experiment matrix and reuse

| Phase | Representation | k | Seeds | Canonical outcomes | Maximum new fits |
|---|---|---|---|---:|---:|
| Screening | H1 | 2–8 | model42 | 7 | 7, expected0 after compatibility audit |
| Screening | H2 | 2–8 | model42 | 7 | 7 |
| Confirmation | At most one explicit H1/H2 choice | one selected k | model42/43/44 | 3 | 3 |

The one-H2-k2 pilot is one of the seven H2 screenings; its completed checkpoint
must be reused by screen, not counted or fitted twice. No automatic confirmation
candidate is selected by the CLI. Review screening first, document the choice,
then pass explicit --candidate and --k; the first choice is frozen and a second
candidate is rejected. A decision to retain S4 instead requires no new
confirmation. No automatic final shortlist is fabricated before results exist.

Read-only manifest inspection found H1 feature-order/W0/KMeans/seed42 matches for
all seven k in the existing Tier2 adaptive manifest:

| k | Existing run |
|---:|---|
| 2 | run_8f85ad862be17076 |
| 3 | run_aa931fc6b9ba342d |
| 4 | run_ae593a83fd426980 |
| 5 | run_9a80c32e9f38cb7d |
| 6 | run_3b0dfaa2f6cc2858 |
| 7 | run_469bd6e60af55da1 |
| 8 | run_594f576919b06db9 |

Reuse is conditional: validate old signature/payloads and exact customer/sample
order; independently scale H1 and compare matrices to frozen E3 columns at
rtol/atol1e-12; replay saved-model predictions and require identical labels.
Floating tolerance permits only numerical roundoff, not altered preprocessing.
If audit fails, stop for review; never silently count a mismatched artifact as
reused. The supplied runner does not automatically refit failed reuse candidates.
Expected new fitting budget after successful reuse: 7 screening + at most3
confirmation =10. Absolute user limits remain14 screening +3 confirmation fits.

Use original KMeans parameters: init=k-means++, algorithm=lloyd, n_init=10,
max_iter=300, tol=1e-4. No GMM refits in Plan01B: the limited targeted screening
is K-means. GMM remains eligible for later plans only within their budgets.

## Evaluation and reporting

- Inner-fit Spearman and Pearson correlations of each old/new feature with
  log1p(n_orders); no validation-based feature redesign.
- Same C20 prefix5/10/20: Spearman, median absolute difference, signed median,
  signed Q1/Q3/IQR and persisted individual differences for distribution plots.
  Old/new features have different scales/estimands; do not rank their raw
  absolute differences as if units were interchangeable.
- Native and fixed R0/R1 Silhouette, history eta², cluster counts/minimum share,
  and ARI against S1/S3/S4 at matching k and evaluation scope.
- Reuse all old inner controls at k2–8. Old official controls exist only at k2;
  if selecting another k, clearly mark the missing same-k official comparison,
  retain inner same-k comparisons and do not create hidden extra control fits.
- Conditional profiles use exact n_orders cohorts, all12 raw features plus3 new
  features, cluster cell n, total cohort n and within-cohort cluster share.
  Inspect small cells explicitly; do not interpret sparse medians as precise.
  Cluster numbers across representations are not semantically aligned labels.
- Resampling stability from Plan01 is not history stability. Prefix feature
  reliability alone is not stability of customer assignments over history.
- Explain separately: number of observed orders, behavioral changes over time,
  cumulative feature definitions, and measurement uncertainty. No causal claims.
- CLI exports factual CSV/parquet metrics. Luna must add completed factual
  results to docs/report.md with a matching chronological execution-log entry;
  interpretations belong in report_new.md/another separate analysis document.
  No results should be written before their artifacts exist.
- Reproducible charts, if added during handoff, must follow AGENTS.md academic
  figure rules and use persisted evaluation tables; do not manually edit figures.

## Budget and execution checkpoint

Initial provisional cap: 3,600 seconds cumulative for this extension, including
feature creation, pilot, screening, scoring and confirmation. This is a planning
cap, not an estimate or permission to run in the present code-only turn.
Distance cache <=2GiB including retained Plan01 reference matrices. New distances
live in /tmp, at most native + R0 + R1 for a scoring set (about600MB at n=5000).
One model at a time, BLAS1/OpenMP4. Resource monitoring samples process peak RSS
and checks the60% system-RAM limit and time budget between chunks, distance
blocks and fits; it does not interrupt a fit midway. Account for possible
single-fit overrun and leave a safety margin before the deadline.

Before a production batch, Luna must report the generated manifest, audit reuse,
free space on workspace and /tmp, feature-cache timing and temporary size,
one-H2-k2 fit/scoring/I/O timing, measured peak RSS, and an extrapolated remaining
runtime. The pilot counts toward the screening cap. If a deadline is not known,
obtain it before committing to a batch that might overrun it. If the estimated
budget/deadline is insufficient, preserve Plan01 and report history dependence
as a limitation; do not silently omit mandatory evaluations or expand the budget.

The CLI is stage-gated; there is no command that automatically runs everything.
After cache and pilot, stop at the execution checkpoint before the full batch.

## Handoff to Plans02–05

Maintain no more than three representations:

1. Full12 W0 baseline S1, always retained.
2. Adaptive9 W0 S4, retained as the completed Plan01 reference.
3. At most one confirmed H1/H2 representation if supported by Plan01B results.

S3 remains a read-only diagnostic control; it does not become a fourth downstream
representation. If no new candidate is supported, keep only the two existing
representations. The actual final shortlist must be recorded after evaluation,
including feature/preprocessing/fit-scope/seed signatures and selection rationale.

Plan04: reuse seed/resampling artifacts only with fully matching representation,
preprocessing, customer/sample IDs, model parameters and seeds. New H2 cannot
inherit S4 stability numbers. Add assignment-level history stability for any new
representation, reusing C20 and prefix caches. Those additional fits belong to a
separate Plan04 budget, not the17-fit maximum here.

Plan05: conditional customer profiling and future behavior validation must be
reported by prior n_orders cohort, with support counts and time-safe future
outcomes. Future outcomes must not enter feature/scaler fitting or candidate
selection. Do not infer future behavior from current-history profiles; do not
access official test. Dataset availability and outcome definitions must be
resolved in Plan05 before execution.
