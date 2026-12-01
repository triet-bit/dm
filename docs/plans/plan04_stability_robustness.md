# Plan 04 — Single Representation Mode

Use only Plan03 reviewed configurations of the single Plan02 representation.
Initialization: seeds 42/43/44 (reuse seed42 reference). Resampling: five 80% train
samples, seeds 4100–4104; refit scaler,  and clustering per sample.
Maximum seven new fits per configuration, 14 total before checkpoint deduplication.
History: prefix 5/10/20/full on common validation C20; frozen full-train pipeline,
and model. Compute all nine official H2 features separately in each prefix.
No S4 substitution, no independent hyperparameter sensitivity grid, no test access.
Publish provenance, checksums, matching, ARI/NMI/Jaccard, raw transitions and
posterior shifts. Missing verified history keeps completion/finalist gate closed.

Execution contract and commands: `docs/single-representation-status.md`.


## Plan04A production contract

Only KM k2 and GMM tied k2, native H2 W0. Initialization preprocessing remains
frozen full-train; resampling refits the entire transform/scaler pipeline on each
80% subset (seeds4100–4104), initialization seed42. Common H2 quality reference
is fixed full train. Confirmation43/44 reuse only after exact matrix, estimator
signature and prediction replay. Maximum14 fits before reuse,12 after verified
KM confirmation reuse. History adds0 fits. No GMM full substitution.

No numerical stability thresholds were locked previously. Before batch, use hard
technical eligibility (integrity, finite outputs, noncollapsed clusters, convergence),
then report stability as trade-offs without a new cutoff. Both technically eligible
candidates advance to Plan05; failures require explicit review. Neither eligible:
blocker, no model search. Plan04 does not lock the final model.

History cohort is validation C20 throughout; full-history partition is a reference,
not truth. Prefix truncation mixes uncertainty, observation volume and behavioral
change. Raw label identity is retained for frozen-model history; Hungarian alignment
is used for independent fits. Report minority cluster Jaccard/retention and sizes,
not only aggregate ARI. Production handoff: docs/plan04/PLAN04_LUNA_HANDOFF.md.
