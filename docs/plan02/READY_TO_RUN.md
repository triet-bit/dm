# Plan 02 — READY_TO_RUN

Implementation hoàn tất; dependency gate cho production vẫn đóng. Chưa chạy
batch Instacart, chưa sử dụng kết quả giả định của Plan 01B, chưa mở test set thật.
Tài liệu này thuộc Plan 02. Root `READY_TO_RUN.md` do session Plan 03/04 tạo nên
được giữ nguyên.

## Chức năng đã implement

- Adapter đọc representation specification động từ publication đã duyệt:
  ordered columns, transformed/scaled/weighted matrices, pipeline provenance,
  fit/eval/metric IDs, history context, R0/R1 và optional compatible model exports.
  Không hardcode tên ứng viên hoặc tên feature. Không scale lại sau weights.
- Preflight kiểm tra checksum, source status, ID alignment/overlap, scope,
  finite values, reference geometry, reuse key và ngân sách. Chặn test scope,
  input chưa publish, số mẫu không đủ, code/input/version thay đổi khi resume.
- PCA full SVD fit trên đúng tập fit, không whiten; q nhỏ nhất giữ >=90% variance;
  skip nếu không giảm chiều. Cùng PCA object cho projection và PCA90. Xuất
  variance/loadings, PC1–log1p(history), BSS theo PC/k từ nhãn P0.
- K-means P0/PCA90 k2..8 seed42, k-means++/Lloyd/n_init10/max_iter300/tol1e-4;
  native/R0/R1 silhouette và DB, eta² lịch sử, cluster sizes, paired ARI.
  Plan 02 không yêu cầu thêm GMM fits; không thêm thuật toán khác.
- B2 lock tối đa ba representations, luôn có Full12 W0; PCA thay slot. Lock ghi
  rationale và registry hash, bất biến trước null. Không chọn rep bằng kết quả null.
- Hopkins D-exponent ổn định số, full fit nearest-neighbor reference,
  constant-column exclusion chỉ cho diagnostic, duplicate/tie/undefined metadata;
  30 seeds 2000..2029, m250.
- VAT deterministic Prim ordering và iVAT MST minimax O(n²), ba mẫu 1.500
  users seeds2100..2102; giữ matrix một seed/rep; preview ba seed để review.
- Matched real/U/G: fit5.000, eval2.000 disjoint IDs; B20 independent streams,
  real/U k1..8, G k2..8, train-only rotated uniform box hoặc fitted Gaussian;
  không refit scaler lên synthetic; rank/tolerance, failures và undefined retained.
- Gap tái dùng U inertia, ddof1, one-SE và boundary/undefined; null maximum
  over k, median/IQR/range/effect, exploratory Monte Carlo tail và resolution.
- Pilot một tendency seed và một U/G replicate/rep. Core reuse chính các fit đó;
  pilot chạy lại không làm mất core evidence. Production null cần pilot đúng
  binding và explicit resource authorization. Không tự giảm B hoặc k-grid.
- Atomic per-fit và per-score checkpoints tách riêng; scoring failure không
  refit model. Exact-key reuse replay nhãn/centers/IDs, không ghi vào registry cũ.
- Isolated manifest/registry, accounting, resource log, remaining budget, factual
  report generator, academic PDF/300dpi PNG và downstream shortlist/specification.

## Kiểm thử đã chạy

```bash
MPLCONFIGDIR=/tmp/plan02-mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest tests/test_plan02_*.py -q
.venv/bin/python -m ruff check \
  src/instacart_mining/evaluation/plan02_*.py \
  src/instacart_mining/visualization/plan02_*.py \
  src/run_plan02.py src/prepare_plan02_inputs.py tests/test_plan02_*.py
.venv/bin/python -m compileall -q src
```

56 tests đạt; scoped Ruff và compileall đạt. Bao gồm uniform/Gaussian/mixture/
discrete Hopkins, D1/D2/exponent stability, exact small MST iVAT, independent null
streams/rank, Gap formula/missing B, PCA leakage/skip/q2, undefined/failure metrics,
checksums/ID/source safety, reuse matching/mismatch/replay, interruption/resume,
immutable binding, pilot ordering và PDF/PNG generation.

CLI smoke đã chạy với synthetic-only fixture:

```bash
MPLCONFIGDIR=/tmp/plan02-mpl OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python src/run_plan02.py smoke \
  --output artifacts/compact/plan02/implementation-smoke-v2
```

Output: `artifacts/compact/plan02/implementation-smoke-v2/results/`.
52 synthetic clustering fits = 14 P0/PCA90 + 38 real/U/G; 0 failed.
Pilot/core reuse không thêm fit ngoài ledger. Publication có `status=complete`,
`toy=true`; 187 payload checksums đều khớp. Null/Gap PNG đã được kiểm tra trực quan.
Đây không phải kết quả nghiên cứu Instacart. Smoke cần directory mới mỗi lần chạy.

Lần full-suite gần nhất: **240 passed, 1 failed**, lỗi ngoài Plan 02:
`tests/test_plan05_runner.py::test_publication_contract_and_sample_scores`,
thiếu `profile_selection_bias.csv`. Full-repo Ruff snapshot sau đó còn lỗi E501
trong `src/instacart_mining/evaluation/plan05_runner.py` đang được session khác sửa.
Không sửa file Plan 05. Scoped Plan 02 đạt độc lập với tình trạng đó.

## Input còn thiếu và dependency gates

1. Shortlist hợp nhất Plan 01/01B đã publish/duyệt, tối đa ba reps gồm baseline.
2. Native fit/eval matrices đúng protocol, IDs/history/sample IDs và provenance
   transform/scaler/history-adjustment/weights. Nhận cả inner_fit/inner_screen hoặc
   train/validation; không đánh tráo scope.
3. R0 Full12 W0 cùng fit protocol; R1 Full12 W4 chỉ khi upstream đã lock.
4. Compatible Plan 01 normalized reuse exports và original canonical provenance,
   nếu có. Không suy đoán compatibility từ tên model/file.
5. Tài nguyên được coordinator cấp riêng, memory quota; xác nhận Plan 01B không
   đang dùng host cho batch. Chưa có quyền chạy batch nặng trong session này.
6. B2 decision sau PCA screening: IDs/rationale/registry hash đã duyệt, trước null.

Không thiếu implementation dependency bắt buộc nào cho test/smoke. Không thể
ấn định con số fit production chính xác khi shortlist/reuse/PCA/B2 chưa tồn tại.

## Schema/interface

Xem [artifact-contract.md](artifact-contract.md) và
[upstream.schema.json](upstream.schema.json). Contract mô tả recipe, native NPZ,
normalized fit key, reuse archives, B2 selection, output columns/status và resume.

Native NPZ chứa `fit`, `eval`, `fit_ids`, `eval_ids`, `fit_n_orders`,
`eval_n_orders`, `score_positions`; transform/scaler đã fit upstream đúng scope.
`pipeline` có `transform`, `scaler`, ordered `weights`, `fit_ids_sha256`,
`source_sha256`. Model metadata/source IDs khác có thể nằm trong pipeline.

B2 selection JSON do người điều phối tạo từ registry sau PCA:

```json
{
  "status": "approved",
  "registry_sha256": "<digest(registry JSON)>",
  "representations": ["<baseline ID>", "<optional approved P0 or PCA90 ID>"],
  "rationale": "<P01/PCA evidence and selection provenance>"
}
```

Thay placeholders bằng quyết định thực tế; hash dùng `digest` của runner,
không phải file SHA256. Không chọn rep bằng tên minh họa.

## Lệnh chạy production chính xác

Chạy từ root repository; `<...>` bên dưới là đường dẫn publication/decision thật.
Chỉ thực hiện các lệnh có `--authorize-batch` sau khi đã được cấp tài nguyên.

```bash
export MPLCONFIGDIR=/tmp/plan02-mpl
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

# Đóng gói input hiện có; không fit, không sửa nguồn. Output phải mới.
.venv/bin/python src/prepare_plan02_inputs.py \
  --recipe <approved-upstream-recipe.json> \
  --output artifacts/compact/plan02/inputs/run01

# Gate kiểm tra nguồn, mẫu, reuse và budget; không fit.
.venv/bin/python src/run_plan02.py preflight \
  --upstream artifacts/compact/plan02/inputs/run01/upstream.json \
  --output artifacts/compact/plan02/run01

# PCA screening và P0/PCA90 k-grids, sau cấp tài nguyên.
.venv/bin/python src/run_plan02.py pca --authorize-batch \
  --upstream artifacts/compact/plan02/inputs/run01/upstream.json \
  --output artifacts/compact/plan02/run01

# DỪNG B2: review PCA/P01 evidence, tạo approved selection; chưa chạy null.
.venv/bin/python src/run_plan02.py lock \
  --selection <approved-plan02-B2-selection.json> \
  --upstream artifacts/compact/plan02/inputs/run01/upstream.json \
  --output artifacts/compact/plan02/run01

# Pilot reuse được vào core. Review pilot_summary/resource_log/batch_budget.
.venv/bin/python src/run_plan02.py pilot --authorize-batch \
  --upstream artifacts/compact/plan02/inputs/run01/upstream.json \
  --output artifacts/compact/plan02/run01

# Sau review pilot và cấp tài nguyên cho core:
.venv/bin/python src/run_plan02.py tendency --authorize-batch \
  --upstream artifacts/compact/plan02/inputs/run01/upstream.json \
  --output artifacts/compact/plan02/run01
.venv/bin/python src/run_plan02.py null --authorize-batch \
  --upstream artifacts/compact/plan02/inputs/run01/upstream.json \
  --output artifacts/compact/plan02/run01
.venv/bin/python src/run_plan02.py report \
  --upstream artifacts/compact/plan02/inputs/run01/upstream.json \
  --output artifacts/compact/plan02/run01
```

Nếu upstream đã có native NPZ contract, bỏ adapter và truyền publication đó
vào `--upstream`. Resume bằng đúng lệnh/stage/output/input/code/version trước đó.
Không tự xóa lock của process khác. Preflight không thay manifest nguồn;
publication mới hoặc pipeline/code thay đổi phải dùng run directory mới.

## Số fit production mới

Đã chạy **0 fit Instacart mới** trong implementation này.
Ngân sách chưa trừ reuse:

`7 × R_input + 7 × R_PCA90_hợp_lệ + 308 × R_final`.

Trừ đúng số P0 fits có canonical signature khớp. Mỗi final rep có 8 real +
20×8 U +20×7 G = 308 sample fits. Gap/Hopkins/VAT không thêm clustering fit.
PCA.fit không tính vào budget clustering. Pilot23 sample fits/rep là tập con
của308; sau pilot còn285 sample fits/rep khi mọi pilot job đã checkpoint.
PCA q>=D/undefined thì không có PCA variant và không bù variant khác.

Với R_input=R_final=3 và ba PCA hợp lệ: tối đa966 trước reuse; R=2 tối đa644;
R=1 tối đa322. Chưa có upstream nên **exact new production fit count: pending**.
`preflight.json` xác minh P0 reuse count, `batch_budget.json` tính exact remaining
null fits sau B2, `fit_accounting.json` ghi số new/reused/failed đã thực sự chạy.
Không nhân `n_init` thành nhiều jobs.

## File thuộc thay đổi Plan 02

- `src/run_plan02.py`
- `src/prepare_plan02_inputs.py`
- `src/instacart_mining/evaluation/plan02_runner.py`
- `src/instacart_mining/evaluation/plan02_tendency.py`
- `src/instacart_mining/evaluation/plan02_pca.py`
- `src/instacart_mining/visualization/plan02_report.py`
- `src/instacart_mining/visualization/plan02_summary.py`
- `tests/test_plan02_adapter.py`, `test_plan02_runner.py`, `test_plan02_tendency.py`,
  `test_plan02_pca.py`, `test_plan02_report.py`, `test_plan02_summary.py`
- `docs/plan02/artifact-contract.md`, `upstream.schema.json`, `READY_TO_RUN.md`
- Private synthetic output dưới `artifacts/compact/plan02/implementation-smoke-*`.

Tái sử dụng `style_experiment_io` cho checksum/atomic JSON và
`style_clustering.history_eta_squared` cho metric lịch sử. Không sửa các module
này, Plan01/01B, dữ liệu, caches, shared registry, report hoặc log chung.

## Vấn đề còn tồn tại / giới hạn thực thi

- Production đang gated bởi upstream publication, B2 decision và tài nguyên;
  không có kết quả hay ETA production được giả định. Pilot ETA chỉ fit-only và
  ghi rõ không bao gồm toàn bộ score/I/O/PCA cost.
- VAT seed consistency cần review ảnh; report không tự đếm cụm hoặc đưa kết luận.
  Null tail chỉ exploratory; không áp ngưỡng Hopkins hoặc multiple-testing claim.
- Guard kiểm tra memory60% approved quota, artifact10GiB, cumulative checkpoint
  time4h giữa jobs. Đây là guard giữa jobs, không phải hard OS memory/time kill.
  Plan02 lock không thay thế coordinator khi các plan khác không dùng cùng lock.
- Input approval attests baseline/R1 identity và upstream train-only preprocessing.
  Runner kiểm tra source/checksum/scope/matrix alignment; không suy diễn identity
  khoa học từ tên feature. Không tự load legacy pickle/joblib; cần normalized
  centers/labels export cho reuse.
- Handoff giữ registry/spec/provenance và ghi rõ inner_fit cần full-train refit
  trong Plan03. Full-train raw tables/declarative preprocessing cho Plan03 là
  upstream dependency riêng; không dùng nhầm sample/null hoặc PCA2D model.
- `report_fragment.md`/figures là output riêng để report owner ghép vào phần
  3.1–3.2 và execution log. Không ghi đè `docs/report.md` đang dùng chung.
