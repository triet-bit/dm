# Plan 03 — Single Representation Mode

Run one representation selected by Plan02: H2 or H2-PCA90. Full12,
Representative5, Adaptive9 and H1 are historical controls only. No feature selection,
weighting changes or privileged k=2 anchor.

Grid: K-means k=2–8 and GMM spherical/diag/tied/full k=2–8: 35 nominal fits.
The importer deliberately does not convert incomplete NPZ estimator state: seven
K-means refits are permitted. Exact local checkpoints are signature-validated and
reused; no name-based reuse. Preflight reports actual remaining fits.

Score native and fixed non-PCA H2: silhouette, DBI, sizes, history eta².
Retain convergence, AIC/BIC and posterior diagnostics for GMM; silhouette per
cluster/negative fraction and conditional history profiles for reviewed candidates.
At most two configurations advance: one K-means and one eligible GMM.
Native H2 only is now locked (PCA90 excluded). Selection protocol, eligibility and
tie-breaking are frozen in artifacts/single/plan03a/run/plan03_execution_manifest.json.
Production handoff: docs/plan03/PLAN03_LUNA_HANDOFF.md. No test access.

Execution contract and commands: `docs/single-representation-status.md`.
