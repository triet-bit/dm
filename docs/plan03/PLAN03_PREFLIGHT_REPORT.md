# Plan03A — production preflight

Status: READY_TO_RUN. Only two grid fits were run; no Plan03B grid or test access.

Binding: official Plan02 publication2 → artifacts/single/plan03a/bound/upstream.json. Raw tables extracted in exact NPZ ID order from the checksummed Plan01B feature table. Bridge verified train/validation matrices against frozen StandardScaler state (rtol1e-10, atol1e-12), no preprocessing refit or double transformation. Population144346/30931; fixed sample5000. Ordered H2 W0, three log1p columns, no PCA.

Input payload checksums are now enforced at load; production metrics use explicit H2 names rather than mislabeling H2 as historical R0. CLI supports a checksummed execution manifest. Shortlist gate limits production to one model per family, at most two.

NPZ conversion intentionally skipped: estimator state incomplete. Seven K-means fits scheduled, one completed as pilot; six remain. GMM28 scheduled, one pilot completed;27 remain. No unverified reuse. Pilot checkpoint predictions replay exactly on train and validation.

| Pilot | Fit s | Predict s | Score s | RSS KiB | Converged |
|---|---:|---:|---:|---:|---|
| kmeans k2 | 0.314 | 0.003 | 0.747 | 785520 | True |
| gmm k2 | 3.387 | 0.027 | 0.509 | 815596 | True |

Runtime projection: equal-k2-cost baseline for remaining6 KM +27 GMM is approximately 112 seconds, excluding hashing/I/O/diagnostics. This is a measured-cost extrapolation, not an upper bound: larger k/covariance and convergence may substantially increase runtime. Reserve up to4h; monitor per-run throughput. Host has15984902144 physical bytes; pilot RSS recorded above. BLAS/OpenMP1; RSS stop ceiling5GiB; no competing heavy batch.

Hopkins audit: Euclidean nearest-neighbor distances; self excluded by row ID; duplicate coordinates are retained as distinct customers and zero distances recorded. Synthetic points uniformly drawn in full-fit bounding box of nonconstant dimensions. Dimension-power sums computed in log space; no unsupported Beta inference. Three-neighbor search always supplies another ID; zero-real-distance proportions retained in upstream_audit.json. High Hopkins measures concentration relative to bounding-box uniform, not evidence of multiple natural clusters. No Plan02 rerun.

Confirmation metrics42/43/44 and zero-distance summaries: artifacts/single/plan03a/run/upstream_audit.json. The evidence supports behavioral segmentation, not established natural clusters.

Provenance limitation: publication_accounting_audit.json records missing old plan02_bridge.py bytes; no direct historical diff is possible. Publication2 accepted as official upstream by user. New downstream binding independently replays data; does not erase historical code limitation. Plan02 artifacts unchanged.

Blockers: none after final regression checkpoint. NPZ reuse declined explicitly, not blocked. No model finalist selected.

Verification checkpoint:21 targeted tests passed; full regression277 passed in30.66s; Ruff and compileall passed. Subsequent resource guard edit checked with targeted regression.

Final handoff hash check: execution manifest, current source hashes and both pilot
payload hashes verified without fits. Final targeted checkpoint:23 passed in8.06s.
Confirmation H2 native Silhouette42/43/44:0.206273/0.206346/0.206208;
history eta²:0.020894/0.021132/0.021285; all converged.
Hopkins zero-real-distance fraction across30 repetitions: median0, mean0.0016,
maximum0.008. These duplicate-point zeros are retained, not removed/imputed.
