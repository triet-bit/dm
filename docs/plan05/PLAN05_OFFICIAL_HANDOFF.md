# Official handoff — Plan04 → Plan05

Project owner explicitly approved both candidates. Shortlist is `complete`,
`approved=true` under the official Plan05 loader contract. This approves business
validation only, NOT a final model or test evaluation. Plan04 complete; no fits added.

Approved shortlist: `artifacts/single/plan04a/run/plan05_finalist_shortlist.json`
SHA256: `339d08e6bff235e771a87dd91d44c2f437341d4763a385592a350fdc2838be6c`
Upstream binding: `artifacts/single/plan03a/bound/upstream.json`
Stability evidence: `artifacts/single/plan04a/run/`; history review report.md31.1–31.2.

- bf792e3033d9b5d7ab0845fcc887cdcef7415d43640378209347222b42b5c788 — kmeans {'algorithm': 'kmeans', 'k': 2, 'seed': 42}
- 7160953fa21a872f5bd7fd01c002308f73c335adb406ea7a3cd8b8f139575bd7 — gmm {'algorithm': 'gmm', 'k': 2, 'seed': 42, 'covariance_type': 'tied'}

Both use native H2 W0 ordered9, frozen train preprocessing and seed42 estimator.
Do not refit models/preprocessing, reopen model/feature search, or substitute GMM full.
Do not perform cluster-specific association rule mining. Test remains locked.

Read docs/plan05/SCHEMA.md, existing examples, src/run_plan05.py --help and
current Plan05 Single Representation plan. Build an isolated production experiment
manifest from the approved shortlist and verified authorized validation sources;
no production Plan05 input manifest is claimed to exist by this handoff.
Do not repeat Plan04 runs or history cache construction.

Preparation commands (paths must refer to correctly scoped authorized inputs):
```bash
.venv/bin/python src/run_plan05.py --help
.venv/bin/python src/run_plan05.py preflight --manifest <verified_plan05_experiment.json>
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan05.py validation --manifest <verified_plan05_experiment.json> --output artifacts/single/plan05/validation --execute-approved-batch
```

Before execution verify source hashes, user splits and time-safe next-order joins.
Use prior only for features; next-order outcomes are external validation, not input
profiling. Compare future behavior within comparable n_orders cohorts, with support
counts/eligibility, uncertainty and appropriate declared comparisons; retain pooled
vs conditional differences. Do not invent outcome/missing handling or selection
thresholds if undecided; resolve per project rules before dependent evaluation.
No association downstream. No clustering fit is needed.

History caveats: C20 minority GMM is425/7608 (5.59%), not the full-validation3652
count. At prefix5 GMM minority retention85.41% but Jaccard0.32039 due708 incoming
majority customers; overall lower switch does not establish history superiority.
Exact agreement and chance-adjusted pairwise ARI answer different questions;
full-history and prefix20 reference comparisons must remain distinct. Full history
is reference, not ground truth. See report_new.md for detailed interpretation.

Publish business-validation results, profiles, conditional future tables, eligibility
and resource records and update factual report/execution-log + separate analysis.
Only after evidence review choose exactly ONE final model and create an immutable
lock under the official workflow. This handoff does not authorize test access or
create that lock. If business-validation outcome protocol or technical signatures
are unresolved, publish blocker rather than bypassing. Stop before test evaluation.
