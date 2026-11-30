## Single Representation Mode — quyết định hiện hành

Quyết định của chủ dự án thay thế mọi chỉ dẫn giữ Full12 hoặc tối đa ba biểu diễn bên dưới.
Plan02 chỉ nhận H2 W0 theo `config/representation_lock.json`; Plan03–05 chỉ nhận
một biểu diễn: H2 hoặc H2-PCA90 được khóa sau paired comparison. Full12/S3/S4/H1
chỉ là đối chứng lịch sử trong Feature Selection; không fit lại chúng.
R0/R1 được phép dùng như không gian chấm metric read-only, không phải ứng viên.
Không khóa thuật toán hoặc k. Không dùng test trong Plan02.

# Compact Research Mode — Master handoff (Plan 02–05)

**Quyết định mới:** thay thế bộ Deadline Mode Plan 02–05, không thay đổi Plan 01 đang chạy. Phạm vi chỉ K-means và GMM (spherical, diag, tied, full). Full12 W0 là baseline chính thức duy nhất. Đây là thiết kế trước thực nghiệm, không phải kết quả.

## 1. Phạm vi và trục báo cáo

Mỗi plan trả lời đúng một câu hỏi: cấu trúc dữ liệu (02), mô hình phù hợp và hạn chế (03), phân hoạch ổn định (04), giá trị nghiệp vụ và xác nhận cuối (05). Bốn phần báo cáo clustering: EDA (4–6 trang); xây dựng và lựa chọn đặc trưng (7–9); phân cụm và đánh giá mô hình (7–9, gộp Plan 02–04); phân tích và xác thực phân khúc (4–5). Tổng mục tiêu 22–29 trang, chưa tính phụ lục, không áp đặt cho toàn bài có Association Rule Mining.

Không chạy Permutation Null, preprocessing sensitivity, PCA whitening/80%/95%/PC1-only clustering, optimizer sensitivity bổ sung, association downstream trong đợt báo cáo. Không tự mở rộng khi kết quả không thuận lợi. Giữ 30 Hopkins, 3 VAT/iVAT seeds, 20 replicate cho mỗi Uniform/Gaussian, Gap k1–8, PCA 2D để nhìn + 90% variance để fit, 4 covariance GMM, k2–8, 3 initialization seeds, 5 resampling, prefix history 5/10/20/full, profiling/future/test. Phần association rules độc lập của nhóm khác giữ nguyên.

## 2. Phân công và dependency

| Owner | Chuẩn bị ngay | Điều kiện chạy batch |
|---|---|---|
| A | Plan 01 hiện hành; xuất artifact hoàn thành | Không thay protocol giữa batch |
| B | Plan 02, toy tests, null/PCA/NN modules | Shortlist P01 được duyệt, pilot và tài nguyên |
| C | Plan 03 + 04: model runner, diagnostics, stability | P02 shortlist rồi P03 shortlist |
| D | Plan 05: prior profiling, observed-final joins cho train/validation | P04 finalists; final test cần gate riêng |
| E | Report: EDA, feature definitions, baseline và template bảng | Chỉ nhận kết quả đã xác minh |

Coordinator phân quyền file theo repo thật, không để hai agent sửa runner/registry/cache/report chung. Worktree riêng từ commit đã xác minh; HEAD không chứa uncommitted changes. Không stash/reset/cherry-pick vào working tree Plan 01 đang chạy. Dữ liệu và artifact upstream read-only; riêng output `artifacts/compact/plan02/`, `plan03/`, `plan04/`, `plan05/` hoặc mapping tương đương. Publish atomic (manifest, checksum, trạng thái complete/partial); không đọc file đang ghi. Một owner cho mỗi canonical fit key; nếu chỉ thiếu metric thì tính từ nhãn/model, không fit lại. Plan 02 dùng runner chung qua adapter, C sở hữu thay đổi runner. Một batch nặng trên một host, chuẩn bị code song song; kiểm soát BLAS threads. Không sao chép dataset nếu có thể đọc absolute path.

## 3. Protocol và ngân sách chung

Giữ split user_id hiện hành, feature prior-only, scaler/PCA fit trên train tương ứng; inner screening nếu Plan 01 dùng, sau đó xác nhận full train/validation. Validation đã dùng lựa chọn, không gọi là test độc lập. Test khóa đến final_lock. Cùng sample IDs/hash (5.000 validation cho metric khoảng cách), R0=Full12 W0, R1=Full12 W4 nếu đã khóa; reference fit trên cùng training protocol. Native scores khác geometry không trực tiếp ngang bằng. Canonical fit key: dataset/hash, ordered columns, fit IDs, transform/scaler/weight/PCA, algorithm params/seed, library version; scoring key thêm split/sample/metric. Không reuse khác key. Lưu labels gắn user_id, pipeline, warnings, failed/skipped, runtime fit/predict/score/I/O. Không count n_init thành nhiều job; bảng dưới là model.fit clustering, không gồm PCA.fit/NN/joins. 

| Plan | Core trần danh nghĩa trước reuse |
|---|---:|
| 01 (không sửa) | 1105 (tham chiếu, xác minh manifest) |
| 02 | 966 (924 sample fits + 42 K-means P0/PCA90) |
| 03 | 105 |
| 04 | 24 (9 seed gồm 3 reference đã có + 15 resampling) |
| 05 | 0 |
| Còn lại 02–05 | 1095 |
| Tổng tham chiếu 01–05 | 2200 |

P02 924 fits = 3×(8 real +20×8 U +20×7 G), trên train sample 5000, eval sample 2000; 42 là trần khi không reuse P0 (3×7×2). P03 3×35; P04 reference seed42 đã có nên tối đa 21 fit mới trước reuse khác. Tổng thực tế thấp hơn; nếu ít hơn 3 reps/models hoặc PCA không giảm chiều thì không bù thêm. So với Deadline Mode 1662 remaining, giảm 567 fit danh nghĩa. Không coi số fit là thời gian: đo throughput thực tế.

Preflight/pilot nhỏ trước batch, reuse nếu tương thích. Báo manifest, số fit/scoring mới, wall-time, peak RSS, cache/disk, ETA theo benchmark. Coordinator duyệt; nếu đã xác minh đúng cùng protocol, không bắt buộc chạy lại pilot. Giới hạn RAM tổng 60% quota, distance cache tổng 2 GiB, artifact mới 10 GiB/plan nếu disk cho phép, ceiling 4h/plan (không phải ETA). Representation-first, giữ reference cache, giải phóng native/null sau k-grid. Checkpoint/resume atomic. Không tự mở rộng, giảm scope sau khi thấy kết quả hoặc thay ngưỡng để làm đẹp báo cáo.

## 4. Handoff contracts

P01 `shortlist.json`/manifest/feature definitions/split IDs/weights/pipeline/metrics/prefix cache → P02 `plan03_representation_shortlist.json`, `representation_registry.json`, tendency/PCA/Null → P03 `plan04_model_shortlist.json`, grid/pipelines/labels/posterior/diagnostics → P04 `plan05_finalist_shortlist.json`, stability/transition metrics → P05 decision table, immutable final_lock, test metrics, summary. Giữ tối đa 3 reps/models gồm Full12 đối chứng (P05 test tối đa 2 models). Mỗi artifact ghi run IDs, commit/hash, protocol, status, limitations. Thiếu upstream thì chỉ chuẩn bị phần độc lập, không đoán shortlist.

## 5. Deadline và fallback

Mục tiêu đóng băng kết quả chính trước 18h Chủ nhật 29/11 ICT; 18–21h dành cho báo cáo, sau đó slide/Q&A; báo cáo thứ Hai 30/11. Đây là mục tiêu, không phải ETA. Không giả định Plan 01 đã xong; cập nhật tiến độ thực. Nếu trễ, bỏ mọi việc ngoài phạm vi trước; xin duyệt giảm số rep từ 3 xuống 2 (Full12 + ứng viên đã chọn bằng bằng chứng P01 trước khi chạy); tương tự giảm shortlist diagnostics/stability. Giữ k-grid/covariance/B trên các rep đã chọn. Nếu không kịp, bàn giao kết quả partial và hạn chế; không mở test khi chưa đủ điều kiện lock. Dành thời gian viết báo cáo ngay, không đợi toàn bộ batch.

## 6. Prompt coordinator

Đọc file này và Plan 02–05 Compact. Giữ nguyên Plan 01 đang chạy. Audit code/artifact, phân quyền worktree, xác minh input contract và benchmark, lập experiment registry tách riêng. Chuẩn bị song song nhưng chạy batch phụ thuộc tuần tự. Dùng scope core, không mở rộng. Xuất kết quả từng stage cho report owner. Giữ kết quả âm/trade-offs. Mỗi mục báo cáo theo câu hỏi → phương pháp ngắn → bằng chứng → quyết định. Full grids/seed/replicate đưa appendix; không tạo số liệu. Chỉ mở test sau lock duyệt.
