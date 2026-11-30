# Plan02 — execution handoff after contract repair

Implementation kiểm tra bằng synthetic fixtures; không có production fit trong phiên sửa.
Không dùng Git: snapshot migration không chứa repository riêng. Dùng .venv/bin/python.

## Contract đã sửa

`representation_mode=single_h2`: đúng một candidate H2, ordered9, W0; baseline flag
không bắt buộc. Historical R0/R1 là NPZ riêng, fit/eval matrices cùng ordered IDs,
fit/eval ID hashes, pipeline, source_sha256 và rationale riêng. Không buộc historical
source hash bằng H2. Không tự sinh R0 từ H2. R0 bắt buộc, R1 nếu upstream có.
Common H2 scoring tự thêm tên `H2`, độc lập `native`, `R0`, `R1`; summary có cột H2.
Final registry lock nhận đúng một H2 hoặc H2__PCA90, không bắt giữ native baseline.
Legacy contract chỉ dùng cho compatibility tests, không dùng cho production H2.

## Thực thi

Đọc plan02_cluster_tendency_representation.md và config/representation_lock.json.
1. Kiểm tra manifests/source hashes/payload hashes. Ba source code Plan01B gốc đã
   đối chiếu hash thành công trong phiên sửa; không thay chúng hay artifact upstream.
2. Nếu thiếu official confirmation: chạy
   `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan01b.py confirm --candidate H2 --k 2`
   rồi `... .venv/bin/python src/run_plan01b.py evaluate`.
   Không chạy preflight ghi đè manifest Plan01B hiện hữu. Các stage dùng guard/hash gốc.
3. Tạo recipe từ artifacts đã xác minh: fit_ids/eval_ids CSV có user_id,n_orders;
   metric_ids CSV đúng5000 IDs; H2 matrices NPY fit/eval, ordered columns và pipeline
   đầy đủ. References R0/R1 có descriptor fit/eval + pipeline/rationale độc lập;
   không fit Full12. R1 dùng đúng weights group_weights(FEATURES,1) của Plan01B,
   không đoán weights từ tên W4. Dùng cùng scope/IDs cho candidate và references.
   recipe status=complete, approved=true, representation_mode=single_h2,
   resources.approved=true, memory_quota_bytes theo tài nguyên thực đo.
4. Package (thay recipe/run paths bằng tên output mới):
   `.venv/bin/python src/prepare_plan02_inputs.py --recipe <recipe.json> --output artifacts/compact/plan02/inputs/<run>`
5. Dùng env OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 cho mọi stage:
   `.venv/bin/python src/run_plan02.py <stage> --upstream <upstream.json> --output <results> --authorize-batch`
   Thứ tự: preflight → pca → lock → pilot nếu chưa có benchmark tương thích → tendency → null → report.
   Lock thêm `--selection <selection.json>`; selection status=approved,
   registry_sha256=digest(registry) từ plan02_runner, representations=[một ID], rationale.
   Không dùng file hash thay canonical digest cho registry_sha256.
6. Chọn H2/PCA90 theo paired metrics/evidence; ưu tiên H2 nếu lợi ích PCA không rõ.
   Khóa trước pilot/tendency/null. Không cần xin phép lại các thao tác trong protocol.
7. Cập nhật factual report/execution-log, diễn giải riêng; visual QA figure; verify
   manifest/shortlist complete đúng1 rep. Không chạy Plan03–05 hoặc test set.

Trần322 fits trước reuse; confirmation thiếu tối đa3 ngoài trần. Synthetic smoke
không là production pilot/ETA. Kiểm tra pilot runtime thật và budgets trước batch.
Không thay seed/grid/sample size/null replicate hoặc representation sau khi thấy null.
Không bypass hash/protocol/resource failure; báo chi tiết nếu có blocker thực tế.

## Production binding đã xác minh trực tiếp

Đã tạo recipe và package; KHÔNG cần tự ghép lại IDs:
- Audit: artifacts/compact/plan02/recipes/h2_verified_v1/binding_audit.json
- Upstream dùng: artifacts/compact/plan02/inputs/h2_verified_v2/upstream.json
- Output dùng: artifacts/compact/plan02/h2_verified_v2
- H2 full_train matrix replay bằng scaler lưu sẵn khớp exact; sample5000 khớp exact.
- Cả ba confirmation manifest/payload seed42/43/44 đã inventory thành công.
- Quota8GiB (RSS ceiling60%); host physical15984902144 bytes. Recheck free RAM trước batch.
- Preflight đã chạy, trần322 fits; không clustering fit trong phiên audit này.

Lệnh tiếp theo (sau kiểm tra không có batch nặng khác):
```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan02.py pca --upstream artifacts/compact/plan02/inputs/h2_verified_v2/upstream.json --output artifacts/compact/plan02/h2_verified_v2 --authorize-batch
```
Sau PCA, review metrics rồi lock/pilot/tendency/null/report như bên trên.
