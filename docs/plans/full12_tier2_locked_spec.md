# Tier 2 — adaptive và quy tắc shortlist đã khóa

Trạng thái: đã phân tích Tier1 và khóa thiết kế; **chưa fit Tier2**.
File máy đọc: `artifacts/full12_feature_weighting/selection/adaptive_manifest.json`
và `tier2_selection_rules.json`. Code quy tắc:
`src/instacart_mining/weighting/tier2_rules.py`.

## 1. Phạm vi và bằng chứng đã chạy

Mục tiêu vẫn là phân biệt phong cách mua hàng theo các khía cạnh đã thống nhất.
Full12 W0 là baseline. Correlation/PCA chỉ dùng inner-fit115.476 khách; phép đo
clustering dùng nhãn inner-screen28.870 và mẫu scoring5.000 đã khóa.
Không xem validation/test trong bước này. Prefix reliability dùng cohort train
35.425 khách đã khóa; prefix20 là reference, không phải ground truth.

Đã tính:25 tập con nội nhóm,175 phân hoạch full-group reference; geometry trên
toàn12.497.500 cặp không thứ tự của cùng5.000 khách;144 paired ablations
(126 K-means và18 GMM); profile raw/context/31 tỷ lệ giờ-ngày cho99 cấu hình
global tại k=2; BSS/eta² của12 feature trên R0. Không có clustering fit mới;
5 PCA fit không whitening phục vụ chẩn đoán, không thay input clustering.

PC1 variance: G1=57.10%, G2=56.43%,
G4=80.79%, G5=45.85%. G3 một biến nên100% là hiển nhiên.

## 2. Quyết định ứng viên theo khía cạnh

- G1: mean_gap và gap_iqr cung cấp thông tin khác nhau. Core giữ cả hai;
  A11/A12 bỏ từng biến trên cùng nền. Không coi tương quan thấp là bằng chứng
  tự động phải giữ hoặc điểm1D cao là bằng chứng có phân khúc rời rạc.
- G2: core giữ mean_basket/basket_iqr. Trend có thông tin hình học riêng,
  đồng thời thay đổi mạnh theo horizon; A02 thêm riêng trend, A16 bỏ trend
  cùng recent trên nền rộng. Không kết luận prefix disagreement là lỗi đo thuần túy.
- G3: distinct tích lũy theo lịch sử. Giữ ở phần lớn ứng viên, có A10/A18
  không dùng distinct. Tăng distinct từ5 lên20 đơn không phải sai số đo thuần túy.
- G4: Spearman reorder–recent trên inner-fit=0.9342.
  Jaccard được giữ trong core như phép đo thành phần giỏ; A03/A04/A07 kiểm tra
  thêm từng rate/cả hai. Geometry Spearman của reorder+Jaccard và recent+Jaccard
  với full-group lần lượt0,9547 và0,9712; không mặc định ba biến tương đương.
  A19/A20 giữ các đối chứng LOFO có kết quả tốt tại k=2 trên nền Full12.
  Hiệu ứng không đồng nhất theo thuật toán: bỏ recent có delta common-space
  Silhouette tại k2 là +0.024137 với K-means và -0.041970
  với GMM full. Không suy kết quả screening K-means là tối ưu cho GMM.
- G5: daytime và concentration mô tả hai tính chất khác nhau. A05/A06/A08
  kiểm tra thêm từng concentration/cả hai, A09/A18 là các đối chứng nền rộng.
  Concentration không bị loại vĩnh viễn chỉ vì liên hệ với n_orders.

Đây là giả thuyết biểu diễn. Core7 là mốc đối chiếu cho matched additions,
không phải bộ feature đã được công nhận tốt nhất. Các tập không có G3 phải
được ghi rõ thiếu đầu vào diversity khi diễn giải, không gọi là giữ đủ năm nhóm.

## 3. Danh sách đóng cho adaptive screening

| ID | n | Feature list đã khóa | Câu hỏi |
|---|---:|---|---|
| A01 | 7 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `distinct_products`, `basket_jaccard_mean`, `daytime_order_share` | Two rhythm/two basket features; Jaccard repetition and daytime timing anchor |
| A02 | 8 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `basket_size_trend`, `distinct_products`, `basket_jaccard_mean`, `daytime_order_share` | Trend adds information beyond mean/IQR |
| A03 | 8 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `distinct_products`, `reorder_rate`, `basket_jaccard_mean`, `daytime_order_share` | Long-history reorder adds to basket overlap |
| A04 | 8 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `distinct_products`, `recent_reorder_rate`, `basket_jaccard_mean`, `daytime_order_share` | Recent reorder adds to basket overlap |
| A05 | 8 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `distinct_products`, `basket_jaccard_mean`, `daytime_order_share`, `hour_concentration` | Hourly concentration adds to daytime |
| A06 | 8 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `distinct_products`, `basket_jaccard_mean`, `daytime_order_share`, `weekday_concentration` | Day concentration adds to daytime |
| A07 | 9 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `distinct_products`, `reorder_rate`, `recent_reorder_rate`, `basket_jaccard_mean`, `daytime_order_share` | Joint versus single reorder rates |
| A08 | 9 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `distinct_products`, `basket_jaccard_mean`, `daytime_order_share`, `hour_concentration`, `weekday_concentration` | Joint schedule concentration |
| A09 | 10 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `basket_size_trend`, `distinct_products`, `reorder_rate`, `recent_reorder_rate`, `basket_jaccard_mean`, `daytime_order_share` | Matched broad-background concentration control |
| A10 | 6 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `basket_jaccard_mean`, `daytime_order_share` | Cumulative diversity on the compact background |
| A11 | 6 | `gap_iqr`, `mean_basket`, `basket_iqr`, `distinct_products`, `basket_jaccard_mean`, `daytime_order_share` | Mean frequency versus irregularity on a fixed background |
| A12 | 6 | `mean_gap`, `mean_basket`, `basket_iqr`, `distinct_products`, `basket_jaccard_mean`, `daytime_order_share` | Irregularity beyond mean frequency |
| A13 | 6 | `mean_gap`, `gap_iqr`, `mean_basket`, `distinct_products`, `basket_jaccard_mean`, `daytime_order_share` | Basket variability beyond mean size |
| A14 | 10 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `basket_size_trend`, `distinct_products`, `basket_jaccard_mean`, `daytime_order_share`, `hour_concentration`, `weekday_concentration` | Remove duplicate rates while retaining Jaccard |
| A15 | 9 | `gap_iqr`, `mean_basket`, `basket_iqr`, `basket_size_trend`, `distinct_products`, `basket_jaccard_mean`, `daytime_order_share`, `hour_concentration`, `weekday_concentration` | Combined frequency/rate history association |
| A16 | 10 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `distinct_products`, `reorder_rate`, `basket_jaccard_mean`, `daytime_order_share`, `hour_concentration`, `weekday_concentration` | Joint horizon-sensitive features on the broad background |
| A17 | 9 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `basket_size_trend`, `distinct_products`, `reorder_rate`, `basket_jaccard_mean`, `daytime_order_share` | Joint rate/schedule history association |
| A18 | 9 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `basket_size_trend`, `reorder_rate`, `recent_reorder_rate`, `basket_jaccard_mean`, `daytime_order_share` | Existing cumulative/schedule matched control |
| A19 | 11 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `basket_size_trend`, `distinct_products`, `reorder_rate`, `basket_jaccard_mean`, `daytime_order_share`, `hour_concentration`, `weekday_concentration` | Cached strongest R0 single-rate ablation at anchor k |
| A20 | 11 | `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `basket_size_trend`, `distinct_products`, `recent_reorder_rate`, `basket_jaccard_mean`, `daytime_order_share`, `hour_concentration`, `weekday_concentration` | Cached alternate single-rate ablation at anchor k |

Chạy mỗi tập với W0 và **active-group W4**, K-means k2..8, seed42, cùng
inner split và5.000 scoring IDs. M3a/M3b cùng tập cột; không scale lại sau
weights. Không thêm tập, alpha hoặc GMM grid sau khi xem kết quả Tier2.

Manifest có **280 cấu hình canonical**;
**28 cấu hình W0 tái sử dụng Tier1**
(A09,A18,A19,A20 ×7k), còn **252 fit adaptive mới**.
Điều kiện reuse gồm IDs, scaler, transform, weights, hyperparameters và versions;
chỉ metadata tên stage/label khác không làm fit thành thí nghiệm mới.

## 4. Anchor và tiêu chí sàng lọc

Khóa **k=2** cho bảng confirmation chính để đối chiếu representation
và thuật toán ở cùng k. Anchor lấy từ Full12 W0 có S_R0 cao nhất trong grid
Tier1; tie bằng S_R1 rồi k nhỏ hơn. S_R0(k2)=0,171318 và S_R0(k3)=0,170490;
độ chênh nhỏ từ một seed không chứng minh k2 tối ưu. Adaptive vẫn chạy đủ k2..8;
các k khác được báo riêng, không tự thay anchor sau khi thấy Tier2.

Eligibility: complete, hội tụ, R0/R1/history hữu hạn, không có cụm rỗng.
Không tự đặt ngưỡng kích thước cụm nghiệp vụ hoặc ngưỡng Silhouette phổ quát.
Ghi đầy đủ cluster sizes; cụm nhỏ không tự được coi là hữu ích.

Pareto **riêng từng thuật toán và từng k** trên: S_R0↑, S_R1↑,
eta² history↓, số feature↓, tỷ trọng cụm nhỏ nhất↑. Không cộng thành một score.
ARI tái hiện baseline và PC1 variance không được tối đa hóa như ground truth.
Reliability/profile dùng để giải thích bằng chứng và rủi ro, không biến thành
một hệ số loại feature tùy ý. Không dùng BIC giữa các feature/scale khác nhau.

## 5. Shortlist — tối đa năm cấu hình tổng cộng

| Slot | Vai trò | Cấu hình |
|---|---|---|
| S1 | M0 baseline | Full12 W0, K-means k2 |
| S2 | M1 weighting | Full12 W4, K-means k2 |
| S3 | M2 gọn | Representative5_35, W0, K-means k2 |
| S4 | M3 adaptive | Chọn theo quy tắc dưới, k2; chưa có kết quả để điền input |
| S5 | Cặp thuật toán chính | GMM full k2, cùng feature/weights với input chính |

S3: gap_iqr, mean_basket, distinct_products, basket_jaccard_mean, hour_concentration. Nó thuộc Pareto của54
Representative5 tại k2; khóa ưu tiên S_R1 rồi S_R0, history thấp hơn,
min-cluster share cao hơn và ID. R1 ưu tiên ở vai trò **đối chứng cân bằng nhóm**,
không được coi là chuẩn chân lý hoặc chiến thắng chung cuộc.
S3 kiểm tra giả thuyết một biến/nhóm; gap_iqr không thay được mọi ý nghĩa của
mean_gap, hour_concentration không thay được thời điểm ban ngày. Không gọi S3
bảo toàn toàn bộ tính chất con của năm khía cạnh; profile đã giữ các biến bị bỏ.

Để chọn S4, chỉ xét adaptive Pareto tại k2. Một ứng viên được gọi là
**observed baseline dominator** nếu S_R0≥S1, S_R1≥S1, eta² history≤S1 và
có ít nhất một cải thiện ở các metric đó hoặc giảm số feature. So với S1:
S_R0=0.171318010,
S_R1=0.186676395,
eta²=0.444848954.

Trong nhóm đạt điều kiện, ưu tiên: ít feature nhất → min-cluster share lớn
nhất → S_R0 cao nhất → S_R1 cao nhất → history thấp nhất → W0 trước W4 → ID.
Điều kiện này là screening mô tả với margin0; epsilon1e-12 chỉ xử lý số học,
**không phải kiểm định non-inferiority/equivalence hoặc bằng chứng có ý nghĩa thống kê**.

Nếu có dominator: S4 là adaptive input chính; S5 dùng cùng feature/weights/k.
Nếu không: input chính vẫn Full12 W0; S5 dùng Full12 W0; S4 chỉ là diagnostic
adaptive Pareto tốt nhất theo S_R0, S_R1, history, số chiều, balance, W0, ID.
Không nới điều kiện sau khi xem kết quả để bắt buộc có adaptive winner.

GMM full k2 được khóa từ baseline GMM cùng k trong Tier1; không grid-search
GMM trên adaptive rồi vượt trần. Không gọi đây là GMM tối ưu trên bộ adaptive.
S4/S5 phải được bind từ code quy tắc, xuất canonical keys và dedup **trước**
confirmation. Không giả vờ đã biết input của hai slot này khi adaptive chưa chạy.

## 6. Confirmation, stability và giới hạn

- Tối đa5 cấu hình × seed42/43/44 =15 fit, scaler/model fit official train;
  predict official validation. Dùng sample validation5.000 hiện có, đúng thứ tự/hash.
- Tối đa5 ×10 resamples =50 fit. Mỗi mẫu floor(0,8×144.346)=115.476 khách,
  không hoàn lại; default_rng(seed).permutation(sorted train IDs), sampling
  seed42..51, model seed42 cố định; cùng membership cho mọi cấu hình.
- Scaler/PCA có tham số và model fit riêng mỗi resample; predict cùng validation.
  Không dùng scaler full-train cho resample. Báo ARI/NMI, profile và cluster-size
  variability; phân biệt initialization với resampling. Không suy CI từ ba cặp seed.
- Bảng so sánh thuật toán chính ghép S5 với S4 nếu có dominator, ngược lại ghép
  S5 với S1: cùng feature, weights, k, fit IDs và eval IDs. N_init/hyperparameters
  giữ theo manifest; không chọn lại input/k/covariance dựa vào validation.
- Max345 fit danh nghĩa; với reuse adaptive hiện tại, **max317 fit mới** trước
  các reuse confirmation/resampling có thể xác minh sau. Đây không phải số fit
  thực tế đã chạy. Số confirmation canonical chính xác chưa thể biết trước khi bind S4/S5.
- Scenario thời gian từ Tier1: 34.2 phút;
  ngân sách4h còn khoảng3.40h theo các
  stage đã đo. Không phải upper bound runtime; launch/IO/convergence mới có thể tăng.
- Distance cache2GiB, process-tree RSS guard60% RAM, một worker ban đầu;
  không tự cấp thêm4h hoặc cắt grid/n_init/mẫu để đáp ứng ngân sách.
- Chưa fit Tier2/Tier3; không dùng test. Final feature selection và số cụm tối ưu
  chưa được kết luận. Validation đã được xem ở nghiên cứu37 model trước,
  không tuyên bố đây là holdout hoàn toàn chưa từng được quan sát.

## 7. Artifact và tái tạo

Các CSV trong `artifacts/full12_feature_weighting/selection/` lưu correlation,
PCA variance/loadings,25 geometry metrics,175 full-group comparisons,144
common-pair comparisons, Pareto theo k, raw/context/profiling và BSS.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python src/analyze_full12_tier1_selection.py
.venv/bin/python src/lock_full12_tier2_spec.py
MPLCONFIGDIR=/tmp/instacart-selection-mpl \
  .venv/bin/python src/publish_full12_tier2_selection.py
```

Các lệnh trên không gọi KMeans.fit hoặc GaussianMixture.fit. Script measurement
khóa cả hai hàm fit để kiểm tra điều đó; PCA được phép như mô tả ở mục1.
Code quy tắc và manifest phải giữ nguyên trong khi chạy Tier2; thay đổi cần
revision có lý do, không sửa sau khi xem kết quả rồi vẫn gọi là specification cũ.
