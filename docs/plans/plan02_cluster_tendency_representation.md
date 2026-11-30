## Single Representation Mode — quyết định hiện hành

Quyết định của chủ dự án thay thế mọi chỉ dẫn giữ Full12 hoặc tối đa ba biểu diễn bên dưới.
Plan02 chỉ nhận H2 W0 theo `config/representation_lock.json`; Plan03–05 chỉ nhận
một biểu diễn: H2 hoặc H2-PCA90 được khóa sau paired comparison. Full12/S3/S4/H1
chỉ là đối chứng lịch sử trong Feature Selection; không fit lại chúng.
R0/R1 được phép dùng như không gian chấm metric read-only, không phải ứng viên.
Không khóa thuật toán hoặc k. Không dùng test trong Plan02.

## Phạm vi và thứ tự thực hiện hiện hành

1. Audit Plan01/01B; confirmation H2 official k2 seeds42/43/44 nếu thiếu.
2. PCA full SVD/no whitening; paired H2/PCA90 k2–8 seed42 cùng IDs/protocol.
   Đánh giá native Silhouette (không so trực tiếp giữa spaces), common H2 và R0/R1
   Silhouette, DB, history eta², paired ARI, dimensions và interpretability/loadings.
3. Khóa một biểu diễn trước Hopkins/VAT/null/Gap; không đổi sau khi thấy null.
4. Hopkins30; VAT/iVAT seeds2100–2102 ×1500; Uniform20; Gaussian20; Gap1–8 reuse U.
5. Trần322 fit trước dedup:14 PCA comparison +8 real +160 U +140 G.
   Confirmation tối đa3 fit ngoài trần. Không chạy lại pilot/cache tương thích.

Ba câu hỏi: history-adjusted data có tendency hay continuum; khác U/G null thế nào;
PCA có lợi ích rõ cho model selection không? Không mặc định tồn tại natural clusters.
Báo cáo chính 2–3 trang: câu hỏi, phương pháp, kết quả, thảo luận/hạn chế, quyết định
Plan03; một bảng và một figure nhiều panel. Seed/replicate/grid ở phụ lục.
`docs/report.md` chỉ factual; thảo luận riêng `docs/report_new.md`; thêm execution-log
khi cập nhật kết quả. Không ghi số liệu trước khi chạy.

# Plan 02 — Cluster Tendency & Representation (Compact)

Đọc `00_COMPACT_RESEARCH_HANDOFF.md` trước. Thay thế Plan 02 Deadline Mode. Chỉ K-means/GMM trong nghiên cứu; Full12 W0 duy nhất. Không thay Plan 01. 

## 1. Câu hỏi và input

Silhouette thấp là do biểu diễn nhiễu/dư thừa, cấu trúc hành vi liên tục, chồng lấn hay hình học ngoài giả định? Tendency không chứng minh có nhiều cụm tự nhiên. Input: shortlist/manifest Plan 01, raw features, context, split/sample IDs, transform/scaler/weights, model labels. Khóa duy nhất H2 W0, đối chiếu manifest Plan01B. Không giả định Representative5 thắng. Nếu chưa có shortlist chỉ chuẩn bị code/toy tests; Full12 pilot khi coordinator cấp tài nguyên.

## 2. Protocol

Giữ split, inner screening nếu đã khóa, fit transform/scaler/weight/PCA trên tập fit tương ứng. Weight sau scaler, không scale lại. K-means k-means++, Lloyd, n_init=10, max_iter=300, tol=1e-4, seed42 (đối chiếu runner trước reuse). Cùng sample IDs, reference R0/R1, native vs fixed reference như file 00. Chẩn đoán tendency trên train/inner-fit, không dùng test. Không chạy preprocessing sensitivity: giữ transform/scaler được chọn ở P01, không tuyên bố tối ưu. 

## 3. Phase A — Hopkins và VAT/iVAT

### A1. Hopkins statistic

Dùng Euclid trong native space, loại cột hằng khỏi tính Hopkins (không âm thầm thay model). Với D chiều không hằng và m=250, lấy m điểm thực không hoàn lại từ tập fit; w_i là khoảng cách tới láng giềng gần nhất khác chính ID; sinh m điểm u đồng đều trong bounding box từng chiều, u_i là khoảng cách tới điểm thực gần nhất. H = sum(u_i^D)/(sum(u_i^D)+sum(w_i^D)). Dùng tính toán ổn định số (log-sum-exp nếu cần), xử lý zero distances; mẫu thực và điểm synthetic phải tách biệt theo vai trò. Lặp 30 lần, seed 2000..2029, cùng sampled IDs giữa representations nếu có thể. Tham chiếu tìm NN là toàn tập fit; nếu phải subsample thì khóa cùng cỡ mẫu và ghi rõ.

Báo median, Q1/Q3, min/max, D, tỷ lệ duplicates/ties và số lần undefined. Kiểm tra unit tests với uniform, Gaussian đơn, mixture tách biệt và dữ liệu rời rạc. Giá trị gần 0.5 tương thích uniform trong điều kiện giả thuyết; gần 1 gợi ý tập trung so với uniform, KHÔNG chứng minh nhiều cụm. Bounds, tương quan, giới hạn miền, duplicates và intrinsic dimension có thể làm H cao. Không áp ngưỡng 0.75 tự động hoặc p-value Beta không kiểm chứng. Có thể dùng exponent 1 như sensitivity, ghi khác convention.

### A2. VAT/iVAT

Mỗi biểu diễn lấy cùng 1.500 user fit, seed 2100,2101,2102; mỗi seed lấy mẫu không hoàn lại. Tính D_ij Euclid float64, đường chéo 0. VAT: bắt đầu từ một đầu của cặp xa nhất (tie-break theo ID); lần lượt thêm điểm chưa chọn có khoảng cách nhỏ nhất tới tập đã chọn (Prim ordering), reorder cả hàng/cột. iVAT: thay khoảng cách bởi minimax path distance (max edge trên đường MST giữa hai điểm), giữ ordering VAT. Không dùng sorted heatmap hoặc shortest-path sum rồi gọi là iVAT. Verify trên matrix nhỏ, tie deterministic, đối xứng, không âm, đường chéo 0. Render heatmap theo thang 0..max của từng matrix, chú thích normalization; nếu so giữa seed/space không diễn giải màu tuyệt đối như cùng đơn vị.

Báo mức nhất quán của các khối qua seed, gradient liên tục, outlier tạo ranh giới. VAT/iVAT là trực quan chẩn đoán, không tự đếm số cụm từ ảnh. Giữ ma trận tối đa một seed/representation; 1500² float64 ~18 MB mỗi matrix chưa tính bản sao. Không triển khai Floyd-Warshall O(n³) trên toàn tập.

## 4. Phase B — PCA tối giản

### B1. Chẩn đoán và kiểm chứng giảm chiều

Mỗi input representation P0: fit PCA sau transform/scaler/weight, full SVD, không whiten, không StandardScaler lại PC scores. PCA 2D chỉ để trực quan (nếu đủ chiều; nếu 1D dùng phân phối 1D), không fit K-means trên 2D riêng. Báo explained variance, loadings, tương quan PC1 với log1p(n_orders), BSS theo PC từ nhãn P0 đã có nếu phù hợp. Sign ambiguity không phải instability; projection không chứng minh overlap toàn space.

Chỉ thử một PCA variant dùng q nhỏ nhất giữ >=90% tổng phương sai; nếu q>=D hoặc không có giảm chiều hợp lệ thì skip, không bù variant. Trường hợp q=2 thì dùng cùng PCA cho cả plot và fit, không chạy thêm bản 2D. Fit K-means k2..8 seed42 trên P0 và PCA90 với cùng train/eval IDs. Reuse P0 nếu key khớp. Báo native/R0/R1 silhouette, DB, ARI paired cùng k, eta² lịch sử, size, và số chiều. Không fit PC1-only; không thử 80%, 95%, whitening hoặc scaler khác. Nếu có metric tương tự, ưu tiên đơn giản/dễ giải thích, không tự coi PCA thắng vì variance hoặc native silhouette. PCA giữ variance không đảm bảo giữ cấu trúc cụm.

### B2. Khóa reps cho tendency sâu và Plan 03

Chọn đúng một: H2 nguyên bản hoặc H2-PCA90. Ưu tiên H2 khi PCA không có lợi ích rõ. Khóa trước khi chạy null, ghi rationale/selection provenance. Hopkins/VAT trên các rep khóa cuối (nếu đã có đúng key thì reuse). Không loại rep vì null bất lợi; bàn giao kết quả âm. Nếu inner-fit khác full train, registry ghi rõ để P03 refit đúng protocol. 

## 5. Phase C — Uniform/Gaussian null và Gap

### C1. Định nghĩa mẫu và hai null models

Với từng biểu diễn khóa ở B2, lấy cùng 5.000 fit IDs seed 2200 và 2.000 screen/validation IDs seed 2201, không giao nhau. Preprocessing đã fit trên tập fit như protocol; chạy các chẩn đoán trong native space đã biến đổi. Mục tiêu chỉ đánh giá **cấu trúc ở cỡ mẫu này**, không so trực tiếp score mẫu với kết quả 144k train. Tính real K-means k=1..8 (8 fit); predict trên 2.000 screen, k>=2 tính Silhouette. Mỗi null tạo train n=5000 và eval n=2000 riêng; B=20 replicate cố định (seed 2300..2319, RNG streams tách theo null/train/eval). Khớp cỡ mẫu, không gian, n_init, k grid, metric và quy tắc chọn score. Không fit scaler lại trên synthetic nếu null định nghĩa trong space đã biến đổi.

- U: uniform trong PCA-rotated bounding box của 5.000 điểm fit thật; fit rotation/center và min/max trên real fit sample, sinh độc lập fit/eval rồi inverse rotation. Rotation giữ đủ chiều, rank-deficient dimension xử lý/ghi rõ. Đây là reference hình học, không phải giả định hành vi thực.
- G: single multivariate Gaussian, mean và covariance ước lượng từ 5.000 fit thật; eigen clip negative do số học về 0, log rank và tolerance. Sinh độc lập fit/eval. Có thể tạo giá trị ngoài miền gốc; không clip vì thay null.

Mỗi U replicate fit k=1..8, G k=2..8. Lưu max silhouette over k=2..8, score theo k, selected k, inertia, cluster size và failed/undefined; không silently bỏ run. So real max với null max tương ứng. Nếu tất cả k không hợp lệ, mark replicate invalid và không tính Monte Carlo p như thể đủ B. Báo median/IQR, empirical range, effect real-minus-null median, tỉ lệ null >= real. Có thể báo (1+count)/(B+1) như Monte Carlo tail estimate, resolution 1/21; với tham số null fit từ dữ liệu, selection và nhiều biểu diễn, chỉ diễn giải exploratory, không tuyên bố kiểm định chính xác hay p<0.05 sau multiple comparisons. Nếu muốn inference mạnh hơn cần independent protocol hoặc tăng B có duyệt.

### C2. Gap Statistic

Tái dùng toàn bộ U runs, không fit trùng. W_k = K-means inertia trên fit sample (sum squared deviations), dùng cùng định nghĩa cho real và null. Gap(k)=mean_b(log W*_kb)-log W_k; s_k=sd_b(log W*_kb)*sqrt(1+1/B), sd ddof=1. Chọn k nhỏ nhất trong 1..7 sao cho Gap(k)>=Gap(k+1)-s_(k+1); nếu không có, báo boundary k=8/chưa xác định trong grid, không tuyên bố 8 là tối ưu toàn cục. W=0 -> undefined, báo nguyên nhân. K=1 là khả năng hợp lệ: không có bằng chứng cần chia nhiều cụm theo đối chứng này. Gap và null silhouette tái dùng model fits nhưng trả lời câu hỏi khác (train dispersion vs held-out separation).

### C3. Kiểm tra interpretation

Bảng mỗi representation: Hopkins, VAT consistency, real vs U/G, Gap k, PC1 domination, conclusion. Hopkins cao + Gaussian null ngang real có thể là cấu trúc liên tục không đồng đều; VAT blocks có thể do feature rời rạc; kết quả khác nhau giữa reps có thể do geometry/selection. Không dùng majority vote để tuyên bố tồn tại cụm. Null không bao phủ toàn bộ cấu trúc có thể; kết luận có điều kiện. Nếu không có bằng chứng cụm tự nhiên vẫn được tiếp tục Plan 03 với mục tiêu segmentation và ghi rõ.
## 6. Budget và checkpoint

| Stage | Trần R=3 |
|---|---:|
| P0 K-means 7×3, trước reuse | 21 |
| PCA90 K-means 7×3 | 21 |
| Real sample 8×3 | 24 |
| Uniform 20×8×3 | 480 |
| Gaussian 20×7×3 | 420 |
| Tổng | 966 |

924 fit chỉ trên mẫu 5.000 train, eval 2.000; A không clustering fit; PCA.fit không tính trong bảng. Nếu R=2 tối đa 644; R=1 tối đa 322 (giả định cả input/final giảm tương ứng). Pilot 1 Hopkins/VAT seed, 1 PCA90 nếu hợp lệ, 1 real k-grid và 1 replicate mỗi null, reuse vào core nếu cùng key. Giữ B=20, không giảm vì kết quả bất lợi. Từng rep chạy k-grid rồi giải phóng matrix; Gap tái dùng U. Preflight kiểm tra formula, sample overlap, metric, synthetic draws, tài nguyên. Sau technical checks và runtime preflight đạt, tự chạy batch trong phạm vi đã được người dùng cho phép. Không chạy khi P01 chiếm tài nguyên. Nếu quá thời gian xin duyệt giảm rep trước null, không thay scope hậu nghiệm.

## 7. Artifact và báo cáo

`plan02_manifest.json`, `representation_registry.json`, `hopkins.csv`, `vat_ivat/`, `pca_metrics.csv`, `pca_loadings.csv`, `null_runs.parquet`, `null_summary.csv`, `gap_curve.csv`, `tendency_summary.md`, `plan03_representation_shortlist.json`, `resource_log.csv`. Registry ghi ordered columns/transform/weights/PCA and fit IDs/hash, model IDs, selection rationale, caveats. Acceptance: matched real/null, Gap reuse U, đúng shortlist, test untouched, failed/undefined được lưu.

Main report phần 3.1–3.2: 1 bảng Hopkins/real vs U/G/Gap k theo rep, 1 hình nhiều panel VAT/iVAT + Gap hoặc null (chọn panel có thông điệp), PCA90 vs P0 gộp bảng lựa chọn mô hình. Không mỗi metric một mục dài; giữ chi tiết seeds/replicates ở appendix. Nêu rõ preprocessing sensitivity và permutation null không thực hiện; không khẳng định đã loại mọi khả năng cấu trúc.

Tham khảo từ plan trước: https://journal.r-project.org/articles/RJ-2022-055/ ; https://pmc.ncbi.nlm.nih.gov/articles/PMC7779163/ ; https://doi.org/10.1111/1467-9868.00293

## 8. Prompt Codex

Đọc file 00 và Plan 02 Compact. Chuẩn bị khi Plan 01 đang chạy, chỉ nhận shortlist đã publish. Khóa reps và manifest, pilot nhỏ, đo budget và xin duyệt. Chạy Hopkins/VAT, PCA90, hai null U/G và Gap reuse. Không mở rộng variant, không test. Xuất shortlist + evidence/caveats cho P03, summary ngắn cho report.
