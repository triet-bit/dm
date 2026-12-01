# Recent Reorder Window Sensitivity Implementation Plan

**Cập nhật thực thi 2026-11-28:** Đã hoàn thành cache, tính W=3/5/10 và Pha A
đo lường trên train, kèm phân phối bảy scalar mới. Xem
[ledger](2026-11-28-style-measurement-progress.md) và
[report](../../report.md). Chưa triển khai/chạy Pha B mô hình hoặc chọn W cuối.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task in the current session. Steps use checkbox (`- [ ]`) syntax for tracking. The original task checklist below includes future model work; current execution status is recorded in the ledger above.

**Goal:** Kiểm tra cửa sổ 3, 5, 10 đơn cho `recent_reorder_rate`, cung cấp bằng chứng để giải thích giữ hoặc thay W=5; không giả định 5 tối ưu.

**Architecture:** Hoàn thành cache feature/order theo kế hoạch đã có, rồi tính các biến thể W từ bảng từng đơn, không quét lại prior-items. Đánh giá chất lượng đo trên train và ảnh hưởng phân cụm trên validation với 11 candidate khác cố định. Tách các chỉ số cửa sổ, metric phân cụm, độ ổn định và profile; dùng cùng bộ dữ liệu cho K-means/GMM.

**Tech Stack:** Python 3.11+, pandas, NumPy, scikit-learn, Matplotlib, pytest, Ruff; không thêm dependency hoặc GPU.

**Spec:** [Kế hoạch xây feature](2026-11-28-customer-style-features.md), đặc biệt mục 7; [hướng dẫn chọn feature](../../how-to-decide-feature.md), mục 3-7. Hướng B và hai vector profiling-only đã được chủ dự án chốt.

## Global Constraints

- Chỉ dùng `prior`; không thay dữ liệu gốc hoặc artifact baseline, không tải dữ liệu.
- Giữ split user_id 70/15/15, seed 42 và ID split hiện có. Không dùng test để chọn W, feature hoặc siêu tham số.
- Phạm vi candidate vẫn là 12 scalar; 31 tỷ lệ giờ/ngày chỉ dùng profiling. Các W là cấu hình của một feature, không phải ba feature cùng đưa vào mô hình.
- W=5 là giá trị khởi đầu đã thống nhất, chưa có bằng chứng tối ưu. Không viết kết luận thực nghiệm trước khi chạy.
- Không tự impute hoặc loại khách khỏi bảng chính. Khách ít hơn W dùng toàn bộ đơn đủ điều kiện, lưu số đơn thực tế.
- Giữ snapshot nguồn, cấu hình, seed, phiên bản và danh sách IDs cho các mẫu đánh giá/lần fit.
- Các hàm trong package nhận/trả dữ liệu; I/O chỉ ở CLI. Root từ `Path(__file__)`; type hints, docstrings, dòng tối đa 100 ký tự.
- Mọi số liệu/hình thực chạy phải vào `docs/report.md`; thêm log tương ứng với lệnh, nguồn, tham số/seed, output và số liệu.
- Figure dùng script tái lập, palette dự án, PDF vector và PNG >=300 dpi; kiểm tra font/nhãn/kích thước sau xuất.
- Chưa thực thi ở lượt lập kế hoạch. Khi triển khai, dự kiến vượt 30 phút thì hỏi trước theo AGENTS.md; không tự giảm dữ liệu hoặc n_init để đạt thời gian.

## Review Focus

1. `recent_reorder_rate` là tỷ lệ gộp theo dòng sản phẩm trong các đơn hợp lệ, không phải trung bình tỷ lệ từng đơn; order_number=1 không vào cửa sổ.
2. Khách ít lịch sử tạo equality cơ học giữa recent/global; cohort đủ 10 chỉ là chẩn đoán, không được âm thầm trở thành tập khách chính.
3. Khi bỏ một đơn, mẫu số phải được trừ cùng tử số; không giả định các dòng sản phẩm cùng đơn là quan sát độc lập để tạo CI nhị thức.
4. Scaler đầu vào fit lại đúng dữ liệu train dùng cho từng lần fit; không gian tham chiếu đánh giá phải cố định và không chứa recent của bất kỳ W nào.
5. Cùng IDs/mẫu validation qua mọi W và thuật toán; chỉ số chưa xác định hoặc GMM không hội tụ phải được lưu và báo, không xóa để lựa chọn có vẻ tốt hơn.

## 1. Hiện trạng và phụ thuộc

Đã kiểm tra repository khi lập kế hoạch:

- Có bảng baseline bốn feature chuẩn hóa, customer split, kết quả K-means và GMM cũ.
- Chưa có `customer_style_features.csv`, `customer_prior_order_features.csv` hoặc module xây tám scalar mới. Cần thực hiện kế hoạch xây feature trước.
- Cấu hình GMM lấy theo Silhouette trong artifact cũ là `gmm_tied_k2`; phép thử này cố định covariance=`tied`, đồng thời khảo sát k=2 và k=3. Đây là lựa chọn làm mốc kiểm soát, không khẳng định tied tốt nhất ở bộ feature mới.

Tạo cache một lần theo [kế hoạch xây feature](2026-11-28-customer-style-features.md). Trong phần nghiên cứu W, chỉ đọc:

- `artifacts/customer_style_features.csv`: 12 candidate gốc, split, các mẫu số/context.
- `artifacts/customer_prior_order_features.csv`: order_number, gap, basket_size, reordered_items theo từng đơn.
- Schema/manifest cùng hash để xác thực hai bảng.

Không cần tính thêm sản phẩm mới, Jaccard mới hoặc đọc lại bảng prior-items cho mỗi W. Giai đoạn xây cache chưa được chạy, nên chưa có thời gian thực đo để cam kết tổng thời lượng.

## 2. Thiết kế cửa sổ và nhóm khách

### Công thức cố định

Với khách u, E_u là các đơn prior có order_number >= 2; lấy L_(u,W) là tối đa W đơn cuối của E_u:

`r_(u,W) = sum(reordered_items trong L_(u,W)) / sum(basket_size trong L_(u,W))`.

Chạy W thuộc **{3,5,10}**. Lưu mỗi cấu hình kèm n_recent_orders, số dòng sản phẩm làm mẫu số, tổng dòng mua lại và số gap chạm trần trong khoảng cửa sổ. Không thay W theo khách, ngoài quy tắc lấy tối đa số đơn hiện có đã chốt.

### Hai cohort chẩn đoán

- **Toàn bộ train:** phản ánh quy tắc triển khai thật, gồm cả lịch sử ngắn.
- **Train có ít nhất 10 đơn đủ điều kiện:** cùng khách cho cả ba W, tránh so các cửa sổ trên các cohort khác nhau. Không dùng cohort này để thay tập fit hoặc loại khách khỏi bảng cuối.

Validation vẫn dùng toàn bộ khách validation đã có; ghi thêm profile theo độ dài lịch sử khi đọc ảnh hưởng. Không chọn mô hình hoặc W bằng test.

## 3. Pha A - Đặc tính đo lường, chưa fit mô hình

Tính trên train, cho từng W và cả hai cohort khi phép đo áp dụng:

1. **Độ bao phủ:** tỷ lệ có ít nhất W đơn đủ điều kiện; median/Q1-Q3 số đơn thực dùng và số dòng sản phẩm của cửa sổ. Mẫu số là số khách của cohort, không phải tổng đơn.
2. **Độ dài cửa sổ:** tổng gap giữa đơn đầu và cuối, gồm m-1 gap nếu dùng m đơn. Đây là tổng ngày được mã hóa, chưa phải ngày lịch chính xác khi có gap chạm trần 30; báo tỷ lệ cửa sổ có gap chạm trần.
3. **Thông tin khác toàn lịch sử:** ECDF của `abs(r_(u,W) - reorder_rate_u)`, tương quan Spearman và tỷ lệ bằng nhau. Đánh dấu equality bắt buộc ở khách có số đơn đủ điều kiện <= W; không diễn giải equality đó là bằng chứng hành vi ổn định.
4. **Độ nhạy khi bỏ một đơn:** lần lượt bỏ từng đơn trong cửa sổ, tính lại tỷ lệ rồi lấy trung bình độ thay đổi tuyệt đối:

   `D_(u,W) = mean_i abs((R_sum - R_i)/(B_sum - B_i) - r_(u,W))`.

   Chỉ tính D khi có ít nhất hai đơn với mẫu số còn lại dương; báo số khách đo được. Đây là phép chẩn đoán delete-one theo đơn, không phải CI hay ước lượng sai số độc lập của từng dòng sản phẩm. D thấp cho thấy ít nhạy với một đơn; chưa tự chứng minh phản ánh phong cách đúng hơn.

Đề xuất bố trí figure đo lường 183 mm, một hàng bốn panel: A độ bao phủ; B ECDF độ dài cửa sổ; C ECDF recent-global; D ECDF độ nhạy bỏ một đơn. Bảng phụ lưu số dòng làm mẫu số, n và mức chạm trần. Không tạo hình giả định trước khi tính.

## 4. Pha B - Tác động lên phân cụm có kiểm soát

### Bộ đầu vào và tiền xử lý

Giữ cố định 11 candidate khác; không tìm lại feature hoặc trọng số theo từng W trong phép thử này:

- mean_gap, gap_iqr;
- mean_basket, basket_iqr, basket_size_trend;
- distinct_products;
- reorder_rate, basket_jaccard_mean;
- daytime_order_share, hour_concentration, weekday_concentration.

So bốn cấu hình: **C0** chỉ 11 biến trên; **C3**, **C5**, **C10** thêm đúng một cột recent ứng với W. Dùng log1p cho mean_basket và distinct_products như baseline; các biến còn lại ở dạng gốc trước StandardScaler. Không log biến trend có thể âm. Fit scaler chỉ trên tập dùng fit mô hình ở từng lượt.

Mục đích là cô lập ảnh hưởng W trong một bộ kiểm soát cố định. Bộ 11/12 này chưa phải bộ feature cuối đã được chọn; nếu sau này thay bộ chung cuối, cần kiểm tra lại độ nhạy W trước kết luận cuối của pipeline.

### Mô hình cố định

| Thuật toán | Cấu hình |
|---|---|
| K-means | k=2,3; k-means++; Lloyd; n_init=10 |
| GMM | k=2,3; covariance_type=tied; init_params=kmeans; n_init=5; max_iter=300; tol=1e-3; reg_covar=1e-6 |

Không quét k=2-8 và mọi covariance cho mỗi W ở phép thử cửa sổ. Giữ cùng k trong các so sánh W; việc tối ưu số cụm/covariance đầy đủ thuộc bước chọn mô hình sau.

### Các lượt fit

- **Lượt chính:** fit toàn bộ train, seed 42, cho cả bốn cấu hình, hai k và hai thuật toán: **16 lượt fit**.
- **Độ ổn định - đề xuất đang chờ trả lời:** 5 tập con, mỗi tập 80% user_id train lấy không hoàn lại, seed 42-46. Dùng cùng tập con cho mọi W/thuật toán, fit lại scaler/mô hình và gán nhãn lên cùng validation: **80 lượt fit bổ sung**, tổng **96**.
- Nếu chủ dự án chọn toàn bộ train với 5 seed thay thế, đo độ nhạy khởi tạo, không gọi là độ ổn định với nhiễu dữ liệu. Tái dùng lượt seed 42 đã có; tổng **80 lượt fit**, không đếm/chạy lại trùng.

Tỷ lệ lấy mẫu con chưa được đồng ý tại thời điểm soạn; đã gửi câu hỏi. Chưa thực thi bước phụ thuộc lựa chọn này.

### Đánh giá giống nhau cho mọi W

- Nhãn, số khách và tỷ trọng cụm: toàn validation.
- Silhouette: cùng **5.000 user_id validation** từ `RandomState(42).permutation` theo thứ tự ID đã lưu, như giao thức hiện có.
- **Thước đo chung chính:** không gian 11 biến không chứa recent, với phép biến đổi/scaler fit một lần trên toàn train và giữ nguyên cho mọi nhãn/lượt fit. Thước đo này không phụ thuộc W nhưng cũng không đo trực tiếp ích lợi của trục recent; phải đọc cùng profile và Pha A.
- Có thể tiền tính ma trận khoảng cách Euclid của mẫu tham chiếu một lần để tái dùng. Ma trận float64 5.000 x 5.000 cần khoảng 200 MB theo kích thước, không phải benchmark RAM thực đo.
- Silhouette trong không gian đầu vào riêng: ghi cho 16 lượt chính như số liệu bổ sung, không dùng hai khoảng cách khác nhau để tuyên bố một W tốt hơn.
- Độ ổn định: ARI giữa từng cặp lượt lặp trên cùng validation, cùng W/thuật toán/k; 5 lượt tạo 10 cặp. Báo median và Q1-Q3; các cặp dùng chung lượt fit nên không xem 10 cặp là 10 mẫu độc lập để tạo p-value.
- Độ nhạy W: ARI giữa các W trong cùng lượt fit/k/thuật toán; mô tả thay đổi nhãn, không gọi ARI cao với W=5 là bằng chứng W=5 đúng.
- Profile: median/Q1-Q3 các chỉ số gốc, n, tỷ trọng, độ dài lịch sử; 31 tỷ lệ giờ/ngày chỉ mô tả sau gán nhãn.
- GMM: ghi hội tụ, số vòng lặp, cảnh báo, posterior; không bỏ cấu hình bất lợi. Silhouette không xác định ghi null cùng lý do. BIC/AIC/log-likelihood chỉ so trong cùng biểu diễn W khi phù hợp, không xếp hạng W bằng chúng.

Figure phân cụm đề xuất 183 mm, bốn panel: A Silhouette K-means; B Silhouette GMM; C ARI ổn định K-means; D ARI ổn định GMM. Hiển thị các giá trị từng lượt/cặp cùng median/Q1-Q3 và phân biệt k=2,3 bằng màu/marker. Seed, cohort và số lượt thực tế ghi rõ.

## 5. Cách đọc kết quả và ra quyết định

Trình bày một bảng theo W gồm độ bao phủ, độ dài cửa sổ, mẫu số dòng, recent-global, delete-one, chất lượng phân hoạch, độ ổn định và hội tụ. Không gộp thành một điểm tổng hợp với trọng số tự đặt.

- Giữ 5 khi các kết quả thể hiện một đánh đổi có thể giải thích giữa lượng quan sát, tính gần đây, độ nhạy với từng đơn và phân hoạch. Chỉ nêu các ưu/nhược điểm thực sự quan sát được.
- Nếu cửa sổ khác có bằng chứng phù hợp hơn, trình bày và thống nhất đổi; không bảo vệ 5 bằng cách chọn riêng metric hoặc cohort có lợi.
- Nếu kết quả ít nhạy trong các W đã khảo sát, có thể giữ mặc định 5 và công bố phạm vi kiểm tra. Không gọi “tương đương thống kê” hoặc “tối ưu duy nhất” khi chưa có thiết kế kiểm định tương ứng.
- Nếu kết quả mâu thuẫn theo thuật toán/k/cohort, báo là chưa đủ cơ sở chốt từ phép thử này. Chưa đặt ngưỡng tự động Silhouette/ARI/coverage hoặc biên tương đương.
- W=4,6 là kiểm tra lân cận có thể đề xuất khi cần; không tự chạy thêm hoặc mở rộng grid sau khi thấy kết quả mà không ghi rõ thay đổi phạm vi/ngân sách.

## 6. Artifact và ngân sách

Đường dẫn dự kiến, chưa có kết quả:

- `artifacts/recent_window_features.csv`: recent, mẫu số, số đơn và span theo user_id/W, cùng split.
- `artifacts/recent_window_diagnostics.csv`: thống kê Pha A theo W/cohort.
- `artifacts/recent_window_model_metrics.csv`: một dòng mỗi cấu hình/k/thuật toán/lượt, kèm mọi trạng thái fit.
- `artifacts/recent_window_validation_labels.npz`: nhãn và ID gốc để kiểm tra ARI/profile.
- `artifacts/recent_window_cluster_profiles.csv`: hồ sơ cụm.
- `artifacts/recent_window_manifest.json`: input hash, feature/role, split, sample IDs/hash, seed, cấu hình, thời gian thực đo, kết quả kiểm tra, số lượt thất bại.
- `docs/figures/fig_recent_window_measurement.pdf`/`.png` và `fig_recent_window_clustering.pdf`/`.png`.
- Số liệu/hình thực chạy trong report, entry cùng thay đổi trong execution-log. Report factual; diễn giải lựa chọn W đưa ra trong trao đổi/ghi chú phương pháp.

Ước lượng thời gian phải bao gồm cả xây cache chưa có, toàn bộ fit, Silhouette, vẽ và kiểm tra. Chưa chạy benchmark nên không cam kết một số phút. Trước full run, dùng điều kiện máy và timing giai đoạn đã có để dự kiến; nếu vượt 30 phút, xin phép trước phần vượt ngân sách. Không giảm ngầm khách, số lần lặp hoặc cấu hình.

## 7. Các task triển khai

### Task 1: Cache đầu vào và công thức cửa sổ

**Files:** prerequisites ở [kế hoạch feature](2026-11-28-customer-style-features.md); create `src/instacart_mining/features/recent_windows.py`; test `tests/test_recent_windows.py`.

**Interfaces:** `build_recent_windows(order_features: pd.DataFrame, windows: tuple[int, ...]) -> pd.DataFrame` trả MultiIndex(user_id,W) với rate, các mẫu số, span/chạm trần, delete_one_sensitivity. Hàm thuần, không fit mô hình.

- [ ] Hoàn thành/kiểm tra cache feature trước theo kế hoạch đã có; kiểm tra baseline guard và hai role 12/31.
- [ ] Viết test tính tay: hai đơn hợp lệ có B=[2,1], R=[1,1] thì rate=2/3, không phải 3/4; W>=2 dùng hai đơn; delete-one mean abs change =1/4. Với W=1 dùng đơn cuối rate=1 và delete-one không xác định.
- [ ] Test span chỉ dùng gap bên trong cửa sổ, không cộng gap dẫn vào đơn đầu; first order không vào eligibility; shuffle giữ kết quả; không đọc đơn train/test.
- [ ] Chạy `.venv/bin/python -m pytest tests/test_recent_windows.py -q`, xác nhận fail trước implement; implement và chạy lại để pass.

### Task 2: Chẩn đoán đo lường và runner mô hình

**Files:** create `src/instacart_mining/evaluation/recent_window_sensitivity.py`, `src/run_recent_window_sensitivity.py`; test `tests/test_recent_window_sensitivity.py`.

**Interfaces:** `summarize_window_diagnostics(windows: pd.DataFrame, customer_features: pd.DataFrame) -> pd.DataFrame`; `evaluate_window_models(features: pd.DataFrame, windows: pd.DataFrame, settings: dict) -> dict`. CLI đọc/ghi; module trả metrics/labels/settings và không I/O. Tái dùng hàm metric/posterior hiện có khi phù hợp.

- [ ] Viết test cohort đủ 10 cố định, giữ cohort chính, đúng coverage và equality cơ học của lịch sử ngắn.
- [ ] Viết test giả lập chỉ số để xác nhận tất cả W dùng cùng train-subset IDs/validation IDs, không đưa profiling-only vào mô hình, reference transform không chứa recent, config lỗi không tự đổi mặc định.
- [ ] Viết integration test nhỏ với mô hình thật cho cả hai thuật toán: đủ nhãn/metric, scaler không fit validation, trạng thái không hội tụ/metric không xác định được ghi đúng. Test số lượt 96 hoặc 80 tùy chế độ đã chốt và không lặp full-train seed 42.
- [ ] Chạy test để thấy fail, implement runner có checkpoint/resume theo input/config hash, chạy lại test để pass. Không chạy dữ liệu thật trong unit test.
- [ ] Khóa checkpoint gồm thuật toán, k, C0/C3/C5/C10, seed, hash train IDs và cache input; full-train seed 42 và subset seed 42 phải là hai khóa khác nhau.

### Task 3: Hình, report và kiểm tra cuối

**Files:** create `src/instacart_mining/visualization/recent_window_sensitivity.py`, `src/visualize_recent_window_sensitivity.py`; test `tests/test_recent_window_figures.py`; output và report/log theo mục 6.

- [ ] Test plot-data có W/cohort/n đúng, không thay null thành 0, seed/sample scope trong metadata; test fixture giá trị nguồn được giữ qua khâu vẽ.
- [ ] Chạy test fail, implement hai hình bốn panel ở 183 mm; PDF vector + PNG 300 dpi, font/palette theo AGENTS.md, không tạo dữ liệu minh họa giả làm kết quả.
- [ ] Chốt chế độ ổn định/ngân sách trước khi thực thi; chạy CLI tính, đánh giá, rồi vẽ; lưu checkpoint để không fit lại lượt đã hoàn tất và hash còn khớp.
- [ ] Kiểm tra độ bao phủ, cột/role, số lượt, sample IDs, metric, cohort và trạng thái fit; xem bản render figure ở kích thước xuất bản.
- [ ] Cập nhật report/log bằng kết quả thật; chạy pytest, Ruff, compileall; bàn giao số liệu, hình và nhận xét có giới hạn đúng như mục 5.

## 8. Tự rà soát

- Công thức tỷ lệ gộp, span, delete-one và hai cohort có test số cụ thể; không tự coi equality là bằng chứng ổn định.
- Cả hai thuật toán và hai k được giữ cố định; không trộn nghiên cứu W với tìm lại toàn bộ mô hình/feature.
- 31 tỷ lệ chỉ profiling; test giữ nguyên; scaler và thước đo tham chiếu có scope rõ ràng.
- Lựa chọn lấy mẫu ổn định còn đang chờ chủ dự án; không coi thời gian/metric/hình là đã có kết quả.
- Chỉ trả plan ở lượt hiện tại. Không chạy thử nghiệm thực trước yêu cầu thực thi và các tham số cần chốt.
