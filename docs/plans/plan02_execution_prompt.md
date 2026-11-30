> Execution handoff hiện hành: đọc `plan02_luna_run_only.md`. Các TODO sửa contract bên dưới là lịch sử và đã được xử lý; không lặp lại chúng.

# Prompt cho model thực thi Plan02

Bạn là người thực thi; phiên trước chỉ cập nhật code, KHÔNG chạy kết quả Plan02.
Đọc AGENTS.md, config/representation_lock.json, Plan01/01B và artifacts tương ứng,
00_COMPACT_RESEARCH_HANDOFF.md và plan02_cluster_tendency_representation.md.
Quyết định Single Representation Mode ở đầu tài liệu có ưu tiên hơn nội dung cũ.

H2 là lựa chọn chính thức theo mục tiêu/trade-off, không thắng mọi metric. Giữ chính
xác ordered9 features, log1p ba cột, StandardScaler fit-only và W0 của Plan01B.
Audit manifest/hashes/source definitions, IDs/split và libraries trước reuse.
Không dùng test; không tải/thay data; không chạy lại Full12/S3/S4/H1.

Đầu tiên hoàn thiện và kiểm thử adapter Single H2 trước production: code đã thêm
representation_mode=single_h2 và cho phép final lock chỉ PCA90, nhưng legacy adapter
vẫn gắn R0 với native anchor. Phải tách common-H2 scoring và historical R0/R1 read-only
reference, truyền provenance/hashes đúng; không giả R0=H2 rồi gọi là Full12 R0.
Audit cả report, summary và downstream consumers để bỏ baseline-in-shortlist gate.
Không thay công thức hoặc sửa artifact Plan01B đã bind. Output mới/version riêng.

Xác minh H2 official confirmation: snapshot hiện chỉ inner7 H2, chưa official.
Nếu thiếu chạy src/run_plan01b.py confirm --candidate H2 --k 2 (seeds42/43/44)
theo protocol gốc; kiểm tra source-hash/portability gate trước, không bypass hoặc
chỉnh manifest cũ. Nếu gate không cho chạy do migration, báo blocker và cách version
hóa adapter thay vì ghi đè. Evaluate/reuse labels và metrics có sẵn.

Viết tests cho single-H2 rejection, PCA-only lock, references khác native anchor,
shortlist một entry và failed/undefined runs; chạy pytest Plan02 + ruff src tests.
Có một lỗi test Plan05 đã biết: expected 'lock schema', actual 'Test IDs require a
SHA256 hash'; ghi rõ nếu vẫn còn, không tự sửa ngoài phạm vi.

Dùng src/prepare_plan02_inputs.py với recipe đã checksum và mode single_h2.
Audit src/run_plan02.py --help và Experiment trước khi chạy các stage:
preflight → pca → lock → pilot nếu chưa có pilot tương thích → tendency → null → report.
Dùng --authorize-batch khi gate yêu cầu: user đã cho phép batch sau technical/runtime
checks. BLAS1/OpenMP4, một batch nặng; benchmark không bịa ETA. Nếu nguy cơ vượt
runtime Compact, leakage hoặc protocol mismatch: báo blocker trước khi tiếp tục.
Không lặp pilot đã xác minh; không refit khi có thể score saved labels/models.

PCA comparison k2–8 seed42 cùng IDs, preprocessing fit-only, PCA full SVD/no whiten,
q nhỏ nhất >=90%; plot2D không là ứng viên clustering riêng. Báo native Silhouette,
common H2 + historical R0/R1 Silhouette, DB, history eta², paired ARI, loadings,
PC1 vs log1p(n_orders), số chiều và interpretability. Native scores khác geometry
không chứng minh ưu thế. Chọn đúng một trước null, ưu tiên H2 nếu lợi ích không rõ.

Hopkins30, VAT/iVAT3×1500, U20 k1–8, G20 k2–8, real k1–8; Gap reuse U.
Trần322 fit trước dedup, confirmation thiếu ngoài trần. Giữ sample5000/2000 và
metric sample protocol, seed/settings gốc; không thêm variants/sensitivity/search.
Báo cả kết quả âm; Hopkins cao không chứng minh natural clusters. Nếu evidence yếu,
Plan03 tiếp tục behavioral segmentation, không gọi natural cluster discovery.

Deliverables: representation_lock.json đã bind confirmation/preprocessing/split,
experiment manifest, registry, Hopkins, VAT/iVAT PDF+PNG, PCA comparison/loadings,
null runs/summary, Gap, resource log, tendency summary, shortlist Plan03 đúng1 entry.
Main report2–3 trang theo câu hỏi → phương pháp → kết quả → thảo luận/hạn chế →
quyết định; một bảng/một hình nhiều panel, full grid/seeds ở appendix. Factual report.md
và matching execution-log; diễn giải report_new.md. Figures academic theo AGENTS.md.
Cập nhật handoff03–05 và mọi stale assumption ba reps; không chạy Plan03–05.
Báo kết quả thật, fit/reuse counts, runtime/RSS, checks và limitations; không tuyên bố
complete nếu thiếu core runs hoặc visual QA.
