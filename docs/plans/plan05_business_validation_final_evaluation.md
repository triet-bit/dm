# Plan 05 — Single Representation Mode

Use up to three reviewed models of the single upstream representation. Frozen
prediction only: zero new clustering fits. Separate input feature profiles from
external next-order outcomes. Report sizes, distributions, n_orders conditional
cohorts, common support, future behavior differences and user bootstrap intervals
(B=500, seed5100). Validate chronology, join cardinality, basket coverage and
eligibility; reject invalid features, do not silently impute outcomes.

Choose exactly one validated model and create immutable final_lock.json before any
final test evaluation. There is no mandatory Full12/baseline model. Test-once and
checksum gates remain enforced. This implementation task does not run test.
No cluster-specific association mining or additional Full12 fitting.

Execution contract and commands: `docs/single-representation-status.md`.

## Source eligibility clarification (before outcome scoring)

Research user split is authoritative. Original eval_set=test indicates unreleased final
basket, not research-test membership. Keep fixed validation population; observed final
basket analysis uses eligible eval_set=train users. Report eligible counts/coverage and
eligibility differences by cluster and history; unobserved outcomes are excluded with
audit, never imputed. Original test final metadata alone is not research-test leakage.
No access to research-test features/predictions/outcomes or test evaluation is authorized.
