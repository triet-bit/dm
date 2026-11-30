# Handoff prompt — Luna, Plan01B execution

Bạn tiếp nhận code Plan01B — History-adjusted Representation. Đọc AGENTS.md và
`docs/plans/plan01b_history_adjusted_representation.md` trước. Người dùng yêu cầu
viết code rồi dừng để handoff; chưa chạy Plan01B trên dữ liệu thật trong lượt
viết code. Không sửa/chạy lại Tier1/Tier2, không dùng test, không thêm thuật toán.

Code:
- `src/instacart_mining/features/history_adjusted.py`
- `src/plan01b_io.py`
- `src/run_plan01b.py`
- `tests/test_history_adjusted.py`

1. Đọc protocol, kiểm tra deadline và tài nguyên. Giữ nguyên các artifact Plan01.
   Chạy tests trước. Không tự sửa code đã bind trong manifest rồi resume; nếu
   cần sửa, dừng và trình bày cách version hóa output mới, không ghi đè kết quả.
2. Chạy preflight (không fit):
   `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan01b.py preflight`
   Báo manifest14 canonical screening,7 H1 reuse candidates, tối đa3 confirmation.
   Manifest phải có hash nguồn, source code và toàn bộ protected Plan01 payload.
3. Báo trước chi phí: cache order-level dùng lại; distinct totals không đủ cho
   rarefaction; cần một pass prior-items,64 partition /tmp. Chưa có thời gian đo
   Plan01B nên không bịa ước lượng. Nếu việc tạo cache dự kiến >30 phút, thực hiện
   quy tắc approval trong AGENTS.md; không coi prompt handoff này là quyền tự
   chạy tác vụ vượt giới hạn hay quyền tăng budget.
4. Khi phạm vi chạy cache/pilot được phép, chạy từng stage với cùng env bên trên:
   `.venv/bin/python src/run_plan01b.py cache`
   `.venv/bin/python src/run_plan01b.py pilot`
   Pilot là H2k2 seed42, nằm trong7 H2 fits; screen phải reuse nó.
5. DỪNG TẠI CHECKPOINT sau cache/pilot: báo formula/brute-force check, cache audit,
   actual feature time/I/O/temp size, fit/scoring time, peakRSS, free disk/tmp,
   projected total time, manifest/dedup counts, vấn đề phương pháp và deadline.
   Không tự chạy batch trước khi checkpoint đã được xem và có chỉ dẫn tiếp tục.
6. Sau chỉ dẫn tiếp tục: `... src/run_plan01b.py screen`; H1 reuse phải khớp
   checkpoint, cohort, thứ tựfeature, W0, scaler matrices, params và labels replay.
   Bất kỳ mismatch nào: dừng, không refit để che lỗi. Chạy evaluate để xem đủ
   H1/H2 và S1/S3/S4 cùng k; chọn ứng viên từ inner-screen, không nhìn validation
   để chọn feature/k. Ghi rõ lý do và trade-off, không gọi đây là locked Tier2.
7. Chỉ khi có quyết định giữ một ứng viên mới: chạy
   `... src/run_plan01b.py confirm --candidate H2 --k 2`
   Đây là ví dụ cú pháp, KHÔNG phải lựa chọn đã được chốt. Thay H1/H2 và k bằng
   quyết định thực tế sau screening. CLI khóa lựa chọn đầu tiên; tối đa3 seeds
   42/43/44 trên officialtrain/validation. Không thử thêm ứng viên trên validation.
8. `... src/run_plan01b.py evaluate` sau screening và sau confirmation nếu có.
   Kiểm tra comparison_metrics.csv (native/R0/R1/history/size/ARI), correlations,
   C20 reliability/differences, exact-n_orders conditional profiles và cell counts.
   Đối chiếu lại kết quả dự đoán và protected hashes trước khi báo hoàn tất.
9. Cập nhật factual report.md + execution-log.md bằng kết quả thật, diễn giải
   riêng trong report_new.md mục Plan01B. Bảng/hình phải tái tạo từ artifact,
   academic style theo AGENTS.md. Cập nhật downstream shortlist tối đa3:
   Full12W0, Adaptive9W0 và tối đa1 ứng viên mới; không thêm S3 thành biểu diễn thứ4.
10. Plan04 reuse stability chỉ khi signature hoàn toàn khớp; newrepresentation
    cần assignment history stability riêng. Plan05 bắt buộc conditional profiling
    và futurebehavior theo prior-order cohort. Không tự chạy các fit ngoài budget
    Plan01B. Nếu không kịp deadline, giữ Plan01 và ghi historydependence là hạn chế.

Báo rõ phần đã chạy, phần chưa chạy và mọi giới hạn. Không báo "ready"/"complete"
nếu cache/reuse/evaluation còn lỗi. Nếu không có deadline, hỏi trước batch phụ
thuộc deadline; không mặc định một mốc thời gian.
