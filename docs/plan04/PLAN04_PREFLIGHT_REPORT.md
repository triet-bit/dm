# Plan04A — READY_TO_RUN

Production binding: exactly KM k2 and GMM tied k2 on native H2 W0. Official train144346,
validation30931 and metric5000 IDs unchanged. Seed42 train/validation IDs, estimator
parameters and predictions replayed. GMM full pilot is not substituted. Plan01–03 unchanged.

History cache: artifacts/single/plan04a/history/manifest.json. C20 cohort **7608**
validation customers, same ordered IDs at5/10/20/full. Raw source hashes and payload checksums
in manifest. Raw orders filtered validation-C20 prior only, item CSV one pass with usecols,
chunksize1000000. Product incidence, timing counts, adjacent baskets restricted per prefix.
Twenty raw-data users seed4200 checked independently for all9 features at all4 views.
Full-history cache matches official H2 at rtol1e-10/atol1e-10. Cache creation **86.67s**.

Precision repair: upstream mean_gap is float32 mean widened to float64. Prefix implementation
previously used float64 mean; corrected to the original precision, not a relaxed tolerance.
Basket indexing avoids repeated scans. No future orders or full aggregate prefix shortcuts.

Reuse: confirmations43/44 are actual trusted KMeans joblib estimators. Source inventories,
parameters, seed, fit scope, exact full-train H2 matrices and validation labels verified;
converted to downstream checkpoint contract with canonical keys. Seed42 reused from Plan03.
Two seed43/44 checkpoints reused; remaining **12 fits** (2 GMM initialization +10 resampling).
No new clustering fit or resampling pilot in Plan04A. Existing production benchmarks suffice
for feasibility; subset scaler refit/resume tested synthetically.

Initialization frozen full-train preprocessing; resampling80% shared membership seeds4100–4104,
model seed42, subset-fitted scaler; quality scores on fixed H2 reference. Hungarian per-cluster
matching for refits and all seed pairs; minority cluster retained explicitly. Frozen history
keeps label identity and reports raw transitions, switch, retention/Jaccard and posterior
confidence/normalized entropy. Full history is reference, not ground truth. Prefix truncation
mixes uncertainty, observation volume and behavior change.

No numeric stability cutoffs existed in the previous plan. Locked before batch: integrity,
finite outputs, noncollapsed partitions and convergence are hard eligibility. Stability scores
are trade-offs, no invented post-hoc cutoff. Both technically eligible candidates advance to
Plan05; failures require review; neither eligible means blocker, no extra search. No final lock.

Resource audit: host15.24GiB RAM, available approximately5.7GiB and52GiB disk at audit.
BLAS/OpenMP1. History process observed approximately0.8GiB RSS. Plan03 production fits:
KM2 about0.31s, GMM tied2 about2.91s. Equal-full-fit-cost extrapolation for5 KM +7 GMM
is about22s fit-only, excluding scoring, hashing, history diagnostics and I/O; not an upper
bound or measured resampling ETA. Plan03A full pipeline observations show feasibility.
Reserve4h ceiling, monitor RSS5GiB/disk10GiB; recheck resources before execute.

Tests: full regression278 passed in37.20s; final targeted12 passed in2.20s including precision,
label permutation, history cohort and resume. Ruff and compileall passed. No Plan04B batch.
Blockers: none. Plan02 historical bridge-byte provenance limitation remains recorded upstream.
