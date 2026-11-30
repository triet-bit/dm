# Stage1

## Phân tích lựa chọn đặc trưng và so sánh K-means/GMM sau Tier 1 và Tier 2

### 1. Mục tiêu và phạm vi

Giai đoạn này đánh giá bộ đặc trưng dùng để phân biệt phong cách mua sắm của
khách hàng, đồng thời kiểm tra liệu phân hoạch có chủ yếu phản ánh lượng lịch sử
mua hàng hay không. Các khía cạnh ban đầu gồm nhịp mua, quy mô giỏ, độ đa dạng,
mức lặp lại và thời điểm đặt hàng.

Tier 1 thực hiện 760 cấu hình screening. Tier 2 hoàn tất 280 cấu hình adaptive
(28 kết quả tái sử dụng từ Tier 1 và 252 lượt fit mới), 15 lượt confirmation và
50 lượt resampling. Tổng cộng Tier 2 có 317 lượt fit mới và 345 kết quả phân hoạch
được ghi nhận. Kiểm tra độc lập đã tái tạo đúng toàn bộ 345 kết quả dự đoán;
kiểm tra resume không phát sinh fit mới. Không sử dụng test set hoặc chạy Tier 3.

Adaptive screening sử dụng inner-fit 115.476 khách và inner-screen 28.870 khách,
đều thuộc official train. Confirmation fit trên 144.346 khách train và dự đoán
30.931 khách validation, với seed khởi tạo 42, 43 và 44. Resampling sử dụng 10
membership chung cho mọi cấu hình, mỗi membership gồm 115.476 khách, tương ứng
80% train lấy phần nguyên; sampling seed 42–51 và model seed cố định 42.

Silhouette dùng mẫu cố định 5.000 khách trong mỗi phạm vi đánh giá. Hai reference
spaces R0 và R1 lần lượt là Full12 W0 và Full12 W4. Các phép so sánh trong cùng
phạm vi sử dụng cùng scoring IDs và reference spaces. Giá trị giữa inner-screen
và validation là các phép đo trên hai tập khác nhau.

Tài liệu này chứa phần phân tích và đề xuất. Số liệu factual và nhật ký thực thi
được lưu riêng tại [report.md](report.md) và [execution-log.md](execution-log.md).

### 2. Kết quả Tier 1: trùng lặp thông tin và ảnh hưởng của lịch sử

Spearman giữa `reorder_rate` và `recent_reorder_rate` trên raw inner-fit là
0,934206. PC1 của nhóm mua lại giải thích 80,7855% phương sai sau tiền xử lý.
Hai quan sát này cho thấy nhóm mua lại có nhiều thông tin cùng biến thiên;
chúng không chứng minh mọi biến trong nhóm hoàn toàn thay thế nhau.

Với Full12 W0, K-means k=2, history η² trên inner-screen là 0,444849. Chỉ số
này là tỷ lệ between-cluster sum of squares trên total sum of squares của
`log1p(n_orders)`. Do đó, nhãn cụm có liên hệ đáng kể với lượng lịch sử mua hàng,
dù `n_orders` không phải đầu vào clustering.

Kết quả hỗ trợ nghi ngờ về ảnh hưởng của lịch sử quan sát. Tuy nhiên, số đơn
prior không đồng nghĩa hoàn toàn với Customer Engagement; chưa thể kết luận
mọi feature đang đo một yếu tố engagement duy nhất hoặc có thể thay toàn bộ
clustering bằng một engagement score.

Không nên xếp hạng các bộ biến chỉ bằng Silhouette trong không gian riêng của
từng model: bỏ biến hoặc thay trọng số cũng thay đổi hình học dùng để chấm điểm.
R0/R1 cung cấp hai thước tham chiếu cố định để đối chiếu các biểu diễn.

### 3. Bộ biến được chọn qua adaptive screening

Quy tắc selection được khóa sau Tier 1 và trước khi chạy Tier 2. Tập adaptive
gồm 20 feature sets, mỗi tập thử W0/W4 và k=2–8 với K-means seed 42.
Confirmation sử dụng anchor k=2; kết quả không chứng minh k=2 tối ưu cho mọi
mục tiêu phân khúc hoặc mức chi tiết nghiệp vụ.

Cấu hình S4 được chọn là A08 W0, run `run_df66545c05a0fe1c`, gồm 9 biến:

| Khía cạnh | Đặc trưng giữ lại |
|---|---|
| Nhịp mua | `mean_gap`, `gap_iqr` |
| Quy mô giỏ | `mean_basket`, `basket_iqr` |
| Đa dạng | `distinct_products` |
| Lặp lại | `basket_jaccard_mean` |
| Thời điểm đặt hàng | `daytime_order_share`, `hour_concentration`, `weekday_concentration` |

Ba biến không còn là đầu vào S4 gồm `basket_size_trend`, `reorder_rate` và
`recent_reorder_rate`; các biến này vẫn có thể dùng để profiling.

Tiền xử lý dùng E3: log1p cho `mean_basket`, `basket_iqr`, `distinct_products`;
signed log1p cho `basket_size_trend` trong những cấu hình có biến này; các biến
còn lại giữ nguyên trước StandardScaler. Scaler chỉ được fit trên tập fit tương
ứng. S4 dùng W0, nghĩa là trọng số các feature bằng nhau sau tiền xử lý.

| Inner-screen, K-means k=2 | Full12 W0 | S4: Adaptive9 W0 |
|---|---:|---:|
| Silhouette R0 ↑ | 0,171318 | 0,171985 |
| Silhouette R1 ↑ | 0,186676 | 0,205264 |
| History η² ↓ | 0,444849 | 0,207572 |

S4 đáp ứng tiêu chí descriptive baseline dominator đã khóa: không giảm hai
Silhouette tham chiếu, không tăng history η² và có cải thiện hoặc giảm số biến.
Trong các ứng viên thỏa điều kiện, quy tắc ưu tiên biểu diễn ít biến hơn theo
thứ tự selection đã lưu. S4 không phải cấu hình có Silhouette cao nhất trong
mọi cấu hình đã thử.

Chênh lệch R0 với Full12 ở screening chỉ là 0,000667. Selection dùng zero margin
và không phải kiểm định noninferiority, equivalence hoặc ưu thế thống kê. Việc
loại đồng thời ba biến cũng không cho phép quy toàn bộ thay đổi cho riêng một
biến bị loại.

### 4. Confirmation trên validation

Các giá trị Silhouette và history η² dưới đây là trung bình ba seed confirmation.
ARI resampling là median của 10 phân hoạch resampling so với phân hoạch full-train
seed 42 của chính slot đó, trên cùng khách validation.

| Slot và cấu hình, k=2 | S_R0 ↑ | S_R1 ↑ | History η² ↓ | ARI resampling median ↑ |
|---|---:|---:|---:|---:|
| S1 — Full12 W0, K-means | 0,171546 | 0,186631 | 0,451208 | 0,989939 |
| S2 — Full12 W4, K-means | 0,169908 | 0,206115 | 0,367817 | 0,994124 |
| S3 — Representative5 W0, K-means | 0,172023 | 0,207075 | 0,141920 | 0,993171 |
| S4 — Adaptive9 W0, K-means | 0,174873 | 0,208844 | 0,207586 | 0,993789 |
| S5 — Adaptive9 W0, GMM full | 0,139497 | 0,158171 | 0,440259 | 0,993093 |

Representative5 gồm `gap_iqr`, `mean_basket`, `distinct_products`,
`basket_jaccard_mean` và `hour_concentration`. W4 cân bằng tổng đóng góp bình
phương trọng số của các nhóm bằng trọng số feature bằng 1/√m với m là số biến
đang dùng trong nhóm; W0 giữ trọng số 1.

S4 duy trì hướng cải thiện trên validation: hai Silhouette cao hơn S1 và history
η² giảm từ 0,451208 xuống 0,207586, khoảng 54% tương đối. Mức giảm này nói về
liên hệ giữa nhãn cụm và `log1p(n_orders)`, không phải giảm 54% một đại lượng
"bias" tổng quát hoặc loại bỏ ảnh hưởng của engagement.

S3 là đối chứng đơn giản đáng giữ: chỉ có 5 biến, Silhouette gần S4 và history
η² thấp hơn. S4 giữ mô tả hành vi chi tiết hơn, nhưng kết quả không cho thấy
mọi tiêu chí đều đòi hỏi 9 biến.

Weighting W4 không cải thiện đồng đều: S2 tăng R1 nhưng giảm R0 so với S1.
Vì R1 được xây dựng theo W4, không thể chỉ dựa trên R1 để kết luận W4 tốt hơn.
Silhouette khoảng 0,17–0,21 cũng chưa cho thấy những nhóm tách biệt mạnh;
nên mô tả là phân đoạn hành vi có chồng lấn.

![Confirmation theo ba seed](figures/fig_full12_tier2_confirmation.png)

*Ba seed khởi tạo cho mỗi slot; điểm biểu diễn từng seed, thanh biểu diễn median
và IQR. Đây là biến thiên theo seed, không phải khoảng tin cậy.*

### 5. So sánh K-means và GMM trên cùng bộ đầu vào

S4 và S5 sử dụng cùng 9 feature, W0 và k=2. GMM dùng covariance full.

| Chỉ số, trung bình ba seed | S4: K-means | S5: GMM full |
|---|---:|---:|
| Silhouette R0 ↑ | 0,174873 | 0,139497 |
| Silhouette R1 ↑ | 0,208844 | 0,158171 |
| DBI R0 ↓ | 2,221794 | 2,566617 |
| DBI R1 ↓ | 1,870145 | 2,239442 |
| History η² ↓ | 0,207586 | 0,440259 |

Trong cấu hình đã kiểm tra, K-means có kết quả thuận lợi hơn theo các tiêu chí
phân hoạch và liên hệ lịch sử đang dùng. Cả hai thuật toán đều có ARI resampling
cao; vì vậy độ ổn định không phải tiêu chí duy nhất phân biệt chúng.

Có hai giới hạn cho kết luận này. Thứ nhất, adaptive feature selection được thực
hiện bằng K-means; đây là so sánh trên đầu vào chung đã chọn, không phải so sánh
cấu hình tối ưu riêng của từng thuật toán. Thứ hai, GMM tối ưu likelihood, còn
Silhouette/DBI đánh giá hình học của nhãn cụm cứng. Chưa đánh giá toàn bộ giá trị
của posterior hoặc mục tiêu mô hình hóa mật độ qua bảng này.

S4 cũng không thắng S1 trên mọi metric: DBI R0 của Full12 W0 khoảng 2,108628,
thấp hơn 2,221794 của S4. Lựa chọn S4 là một trade-off đa tiêu chí.

### 6. Profile của hai cụm S4

Profile dưới đây dùng toàn bộ 30.931 khách validation, S4 full-train seed 42.
Các giá trị feature là median trong cụm. Nhãn 0/1 chỉ là định danh.

| Chỉ số | Cụm 0 | Cụm 1 |
|---|---:|---:|
| Số khách | 18.815 | 12.116 |
| Tỷ trọng khách | 60,83% | 39,17% |
| Số đơn prior | 14 | 5 |
| `mean_gap`, ngày ghi nhận | 12,70 | 18,29 |
| `mean_basket`, sản phẩm/đơn | 11,21 | 5,43 |
| `basket_iqr`, sản phẩm/đơn | 6,00 | 2,00 |
| `distinct_products`, sản phẩm | 75 | 21 |
| `basket_jaccard_mean` | 0,1365 | 0,1833 |
| `daytime_order_share` | 0,6667 | 0,6667 |

Cụm 0 có giỏ lớn hơn, dao động kích thước giỏ lớn hơn, độ đa dạng tích lũy cao
hơn và thành phần giỏ liên tiếp ít giống nhau hơn. Cụm 1 có giỏ nhỏ hơn, dao động
thấp hơn và mức duy trì thành phần giỏ cao hơn.

Khách trong cụm có nhiều đơn hơn lại có Jaccard thấp hơn. Đây là dấu hiệu rằng
phân hoạch không chỉ tăng đồng loạt mọi chỉ số theo một chiều hoạt động cao–thấp.
Tuy nhiên, số đơn median vẫn khác nhau rõ, 14 so với 5; chưa thể coi phân hoạch
là phong cách mua sắm độc lập với lượng lịch sử. Tỷ lệ đặt ban ngày có cùng
median giữa hai cụm, nên chưa phù hợp làm đặc điểm nổi bật để đặt tên cụm.

### 7. Độ ổn định và giới hạn reliability

S4 có ARI resampling median 0,993789, IQR [0,992852; 0,996051]. ARI nhỏ nhất
giữa ba cặp seed confirmation là khoảng 0,993400. Kết quả ít nhạy với khởi tạo
và thay đổi mẫu khách train trong phạm vi đã thử.

Độ ổn định này khác với độ ổn định khi một khách có ít đơn hơn hoặc thay đổi
hành vi theo thời gian. Reliability dùng cùng 35.425 khách train có ít nhất 20
đơn prior, tính lại feature trên prefix 5/10/20, với prefix20 làm reference,
không phải ground truth.

Spearman prefix5 so với prefix20 của `hour_concentration` khoảng 0,309 và
`weekday_concentration` khoảng 0,431. Hai biến này vẫn được S4 giữ lại.
`distinct_products` tiếp tục là biến tích lũy; tại prefix5, median signed
difference so với prefix20 là −45 sản phẩm.

Do đó, selection cải thiện các tiêu chí hiện tại nhưng chưa giải quyết hoàn toàn
độ nhạy theo lượng lịch sử. Prefix truncation còn trộn ảnh hưởng lượng dữ liệu,
thay đổi hành vi theo thời gian và tính tích lũy của feature; không quy mọi sai
khác thành measurement noise.

![Độ ổn định resampling](figures/fig_full12_tier2_stability.png)

*Mỗi slot có 10 resample; ARI/NMI so với full-train seed42 của chính slot đó.
Điểm biểu diễn từng lần chạy; box biểu diễn median và IQR.*

### 8. Đề xuất cho bước báo cáo và demo

Giữ S4 làm cấu hình chính, S1 làm baseline và S3 làm đối chứng đơn giản. S5 là
GMM đối chiếu trên cùng bộ đầu vào S4. Chưa cần mở thêm vòng tìm kiếm feature
chỉ để phục vụ demo; nên tập trung trình bày trade-off và profile của các cụm.

Kết luận phù hợp với bằng chứng hiện có:

> Bộ 9 biến được chọn bằng quy tắc đa tiêu chí đã khóa và được kiểm tra trên
> validation qua ba seed khởi tạo và mười mẫu train. Bộ biến duy trì chất lượng
> phân hoạch, giảm liên hệ với độ dài lịch sử so với Full12 và cho kết quả ổn
> định trong các phép thử đã thực hiện. Ảnh hưởng của lịch sử vẫn còn; chưa thể
> khẳng định các cụm phản ánh phong cách mua sắm hoàn toàn độc lập với mức độ
> hoạt động của khách hàng.

### 9. Nguồn kết quả và khả năng tái lập

- Kết quả factual: [report.md, mục 25.3–25.5](report.md).
- Quy tắc Tier 2: [full12_tier2_locked_spec.md](plans/full12_tier2_locked_spec.md).
- Tier 1: `artifacts/full12_feature_weighting/tier1/metrics.csv`.
- Phân tích Tier 1 và adaptive manifest:
  `artifacts/full12_feature_weighting/selection/`.
- Tier 2: `artifacts/full12_feature_weighting/tier2/official_metrics.json`,
  `shortlist_binding.json`, `initialization_stability.csv`,
  `validation_cluster_profiles.csv`, `independent_completion_audit.json` và
  `resume_verification.json`.
- Reliability: `artifacts/full12_feature_weighting/pilot/feature_reliability.csv`.
- Figure: sinh từ `src/summarize_full12_tier2.py`; tài liệu này tái sử dụng hình
  đã xuất, không chỉnh sửa artifact hình.

Thời gian Tier 2 là 5.845,1 giây; tổng pilot, Tier 1, selection và Tier 2 là
7.987,2/14.400 giây. Peak process-tree RSS Tier 2 là 0,807 GiB.

<!-- plan01b-analysis:start -->

## Stage1B — Plan01B: History-adjusted Representation

### Phạm vi đã hoàn tất

Cache, pilot, screening và evaluation trên inner train đã hoàn tất. Có7 fit H2
mới và7 H1 reuse; chưa confirmation trên official validation. Đây là vòng
exploratory sau Plan01, không thuộc locked Tier2. Chi tiết factual xem
[report.md, mục25.6](report.md).

### Hiệu chỉnh feature giảm rõ liên hệ với số đơn

Spearman của distinct_products với log1p(n_orders) giảm từ0,6731 xuống0,0808
khi thay bằng expected_distinct_3_orders. Trị tuyệt đối Spearman của concentration
hour giảm từ0,6147 xuống0,1792; weekday từ0,4538 xuống0,0687.

Rarefaction chuẩn hóa quy mô lịch sử được lấy mẫu về3 đơn nên giảm cơ hội tích
lũy product ID chỉ vì có thêm đơn. Nó vẫn phản ánh kích thước giỏ và mức chồng
lấn sản phẩm, không phải độ đa dạng thuần túy độc lập với mọi hành vi khác.

Pairwise concentration đo xác suất hai đơn khác nhau cùng category. Feature cũ
đo tỷ lệ ở category phổ biến nhất. Vì estimand thay đổi, phần khác biệt không
thể quy hoàn toàn cho loại bỏ history dependence. Pearson và Spearman của giờ
cũng khác nhau (−0,0203 và0,1792), nên không coi correlation Pearson gần0 là
bằng chứng không còn quan hệ.

### Reliability cải thiện nhưng lịch sử ngắn vẫn bất định

Spearman prefix5→20 của diversity tăng0,8588→0,9035; hour tăng0,3088→0,3762;
weekday tăng0,4309→0,4721. Tại prefix10, các cặp tương ứng là0,9360→0,9578;
0,5424→0,6615;0,6547→0,7215. Pairwise timing vẫn có độ ổn định thứ hạng hạn
chế khi chỉ có5 đơn. Không so trực tiếp raw absolute differences của hai đại
lượng có thang đo/ý nghĩa khác nhau để kết luận mức cải thiện.

Prefix truncation còn trộn lượng quan sát, biến đổi hành vi theo thời gian và
measurement uncertainty; prefix20 không phải ground truth. Chưa có assignment
history stability hoặc future behavior validation cho H2.

### Chất lượng phân hoạch là trade-off

| representation | silhouette_native | silhouette_R0 | silhouette_R1 | history_eta_squared | min_cluster_share | ARI_S4 |
|---|---|---|---|---|---|---|
| S1 | 0.171318 | 0.171318 | 0.186676 | 0.444849 | 0.474784 | 0.330120 |
| S3 | 0.269514 | 0.170580 | 0.205130 | 0.144485 | 0.354070 | 0.676572 |
| S4 | 0.206546 | 0.171985 | 0.205264 | 0.207572 | 0.395532 | 1.000000 |
| H1 | 0.197004 | 0.146165 | 0.168872 | 0.045455 | 0.374195 | 0.536211 |
| H2 | 0.205062 | 0.144557 | 0.167594 | 0.020643 | 0.352477 | 0.459029 |

Tại k2, H2 có history η²0,02064, thấp hơn H1(0,04546) và S4(0,20757).
Tuy nhiên R0 giảm0,17199→0,14456 và R1 giảm0,20526→0,16759 so với S4,
tương ứng khoảng15,9% và18,4%. H2 cũng có R0/R1 thấp hơn H1 một lượng nhỏ.
Vì vậy, chưa thể gọi H2 là cấu hình thắng đồng thời về chất lượng và lịch sử.

Native Silhouette H2=0,20506 mô tả hình học của không gian mới. Không dùng nó
để tuyên bố H2 tốt hơn S4, vì hai native spaces khác nhau. Ngược lại, R0/R1
vẫn chứa các chiều cũ nhạy với lịch sử: giảm điểm trong reference spaces không
đủ để kết luận mọi cấu trúc hành vi của H2 đều kém hơn. Hai kết quả cần được
trình bày cùng profile và mục tiêu nghiên cứu.

ARI H2 so với S4 tại k2 là0,4590; H2 tạo một phân hoạch khác đáng kể, không
chỉ thay đổi nhẹ nhãn cũ. ARI ở đây đo agreement giữa biểu diễn, không phải
độ ổn định qua seed hoặc resampling. min cluster share H2=35,25%, không xuất
hiện cụm cực nhỏ tại k2. Trong H2, k2 có native/R0/R1 cao nhất và history η²
thấp nhất trong k2–8 đã thử; đây là quan sát exploratory, chưa phải kiểm chứng
k tối ưu trên official validation.

### Conditional profiling và quyết định tiếp theo

Các median dưới đây so khách có cùng số đơn, giúp xem khác biệt hành vi còn
xuất hiện khi giữ cố định lượng lịch sử. Bảng mô tả không phải kiểm định độc lập
của feature, vì chính các feature đã được dùng để tạo nhãn cụm.

| n_orders | cluster | n | cohort_n | mean_basket | expected_distinct_3_orders | basket_jaccard_mean |
|---|---|---|---|---|---|---|
| 5 | 0 | 1374 | 2352 | 12.000000 | 29.600000 | 0.125047 |
| 5 | 1 | 978 | 2352 | 4.800000 | 11.350000 | 0.182292 |
| 10 | 0 | 705 | 1059 | 11.200000 | 27.666667 | 0.135843 |
| 10 | 1 | 354 | 1059 | 4.700000 | 11.112500 | 0.215795 |
| 20 | 0 | 291 | 414 | 11.250000 | 28.025439 | 0.139976 |
| 20 | 1 | 123 | 414 | 5.000000 | 12.206140 | 0.209061 |

Cần đọc kèm cell counts, phân phối và các cohort còn lại trong file gốc;
không dùng riêng các cohort trích dẫn để suy rộng cho mọi khách. Profiling
cùng n_orders giảm một nguồn nhiễu nhưng không giữ cố định mọi yếu tố hành vi.

Giữ S4 là cấu hình chính đã có confirmation/stability của Plan01. H2 k2 là
ứng viên exploratory hợp lý nếu ưu tiên giảm liên hệ với lượng lịch sử, nhưng
chưa được xác nhận và không tự động thay S4. H1 là đối chứng cho việc bỏ ba
biến, cho thấy phần lớn mức giảm history η² cũng có thể đạt bằng cách bỏ chúng.
Việc chốt một ứng viên mới/confirmation vẫn cần quyết định dựa trên trade-off
đã quan sát; báo cáo này không tự chạy confirmation hoặc mở thêm feature search.

Handoff Plan02–05 giữ tối đa3 biểu diễn: Full12W0 baseline, Adaptive9W0 S4 và
nếu được chốt, H2k2 là ứng viên thứ3. S3/H1 vẫn là controls, không thêm thành
biểu diễn thứ4/thứ5. Chỉ tái sử dụng seed/resampling khi signature tương thích;
H2 không được kế thừa stability numbers của S4. Plan04 cần bổ sung history
stability cho biểu diễn mới; Plan05 cần conditional customer profiling và
future behavior validation theo cohort số đơn. Không dùng test.

### Giới hạn và khả năng tái lập

Đã audit14 prediction arrays và protected Plan01 hashes, không fit thêm model.
Correlation/η² giảm không chứng minh loại bỏ hoàn toàn history dependence,
không có ý nghĩa nhân quả và không thay thế kiểm chứng tương lai. Không có
confirmation, seed/resampling stability hoặc future behavior evaluation cho
H2 trong artifact hiện tại.

Nguồn chính: artifacts/plan01b_history_adjusted/evaluation/;
[protocol](plans/plan01b_history_adjusted_representation.md).
Script xuất báo cáo: src/publish_plan01b_report.py;
audit và native-score supplement nằm trong artifacts/plan01b_reporting/.

<!-- plan01b-analysis:end -->

## Plan02 interpretation and Plan03 handoff — 2026-11-29

H2 remains the single representation for Plan03. PCA90 reduces dimension from 9 to 7, but common-H2 Silhouette and DB changes across k=2–8 are small; paired ARI is 0.907–0.992. There is no clear clustering benefit that warrants replacing the user-selected H2 trade-off. R0/R1 are historical read-only scoring geometries, not candidates.

Tendency evidence is mixed in what it can establish. Hopkins is near one for all 30 runs, while real maximum Silhouette (0.2091) exceeds the median of each fitted null distribution (Uniform 0.1583; Gaussian 0.1692). Gap selects k=2 under the specified one-SE rule. These diagnostics do not demonstrate natural clusters; the null runs are exploratory and Hopkins is not proof of cluster structure. Plan03 should proceed as behavioral segmentation and avoid claiming natural-cluster discovery unless its own evidence supports that claim.

Plan03 input: `artifacts/compact/plan02/h2_verified_v2_publication2/plan03_representation_shortlist.json` (one entry: H2, W0, ordered9; train-fit preprocessing and validation evaluation; test_access=false). Publication provenance caveat: original run binding remains unchanged; publication2 binds the current source snapshot. The prior `plan02_bridge.py` source bytes were not available for direct diff in the migrated snapshot. Its current role is downstream publication/import validation; it is outside the Plan02 fitting/scoring path. No clustering fits were repeated for report publication.

## Phần 3 — Phân cụm và lựa chọn mô hình: kết quả Plan03

### Câu hỏi nghiên cứu

Trên biểu diễn H2 đã khóa, K-means và GMM tạo ra các phân hoạch có mức phân tách,
liên hệ với lượng lịch sử và quy mô phân khúc như thế nào? Mục tiêu ở giai đoạn
này là chọn ứng viên cho kiểm tra độ ổn định, chưa phải chọn final model hoặc
khẳng định tồn tại các nhóm khách hàng tự nhiên.

### Phương pháp kiểm chứng

Sử dụng duy nhất H2 W0 nguyên bản với chín biến, không PCA. Ba biến
`mean_basket`, `basket_iqr`, `expected_distinct_3_orders` được log1p; StandardScaler
đã fit trên 144.346 khách train được giữ cố định. Validation gồm 30.931 khách;
Silhouette và DB dùng cùng sample 5.000 IDs. Không sử dụng test.

Grid gồm K-means k=2–8 và GMM k=2–8 với bốn covariance spherical, diag, tied,
full. Tổng 35 jobs hoàn tất: hai checkpoint pilot được reuse và 33 fit mới;
tất cả được ghi converged, không có warning được lưu. Các cấu hình đủ điều kiện
được xét theo Pareto về H2 Silhouette, DB, history η² và min cluster share,
sau đó áp dụng tie-breaking đã khóa. Giữ tối đa một ứng viên mỗi họ;
k=2 không được áp đặt từ kết quả Gap của Plan02.

### Kết quả chính

| Tiêu chí | K-means k=2 | GMM tied k=2 |
|---|---:|---:|
| H2 Silhouette, sample n=5.000 | 0,20627 | 0,27176 |
| Davies–Bouldin, cùng sample | 1,87660 | 1,70565 |
| History η² của log1p(n_orders), full validation | 0,02089 | 0,02278 |
| Quy mô hai cụm, full validation | 10.810 / 20.121 | 27.279 / 3.652 |
| Tỷ trọng cụm nhỏ nhất | 34,95% | 11,81% |
| Silhouette âm, toàn sample | 8,48% | 5,90% |

GMM tied k=2 có Silhouette cao hơn và DB thấp hơn ứng viên K-means trên cùng
không gian H2 và cùng sample. Đổi lại, phân hoạch GMM lệch hơn: 88,19% khách
validation thuộc một component. K-means có history η² thấp hơn và phân chia cân
bằng hơn. Hai mô hình vì vậy được giữ để kiểm tra stability thay vì chọn ngay
một cấu hình cuối cùng.

Phân bố Silhouette cho thấy chất lượng không đồng đều giữa các cụm. Trong
sample K-means, tỷ lệ âm là 24,58% ở cụm 0 và 0% ở cụm 1; tỷ lệ gộp là 8,48%,
không phải 24,58%. GMM có tỷ lệ âm 4,41% và 17,18% theo hai component;
tỷ lệ gộp là 5,90%. Các tỷ lệ này được tính trên sample khoảng cách, không phải
toàn bộ 30.931 khách validation.

GMM tied ghi train AIC 2.859.031, BIC 2.859.663 và validation log-likelihood
−9,89408. Đây là tiêu chí mật độ của GMM, không phải thước đo để so trực tiếp
với K-means. Posterior lớn nhất trung bình 0,9674 và trung vị 0,9996;
entropy chuẩn hóa trung bình 0,1158 phản ánh độ chắc chắn theo mô hình đã fit,
không phải độ chính xác hoặc bằng chứng về các loại khách hàng tự nhiên.

### Thảo luận và hạn chế

History η² thấp cho thấy phân hoạch có liên hệ nhỏ theo phép đo này với lượng
lịch sử, không chứng minh độc lập hoàn toàn. Conditional profiling theo n_orders
cung cấp mô tả ở các cohort lịch sử tương tự; các khác biệt trên chính chín biến
đầu vào vẫn là profiling nội tại, không phải external business validation.
Việc phân khúc có khác biệt về hành vi tương lai khi giữ lượng lịch sử tương tự
hay không cần được kiểm tra riêng ở Plan05.

Kết quả Plan02 và Plan03 hỗ trợ tiếp tục behavioral segmentation; chưa đủ để
khẳng định natural clusters. Validation đã dùng để lựa chọn, nên các score này
không phải đánh giá độc lập cuối cùng. Stability qua seed/resampling và lượng
lịch sử vẫn cần Plan04. Hạn chế provenance của Plan02 publication2 được giữ
nguyên: snapshot không có code bytes bridge cũ để diff trực tiếp; binding mới
và matrix replay không xóa bỏ hạn chế lịch sử đó.

### Quyết định chuyển sang Plan04

Chuyển đúng hai cấu hình: **K-means k=2** và **GMM tied k=2**, đều dùng H2 W0.
Chưa khóa final model. Plan04 đánh giá độ ổn định và trade-off của hai ứng viên;
không tự động ưu tiên GMM chỉ vì Silhouette cao hơn. Không fit lại Full12,
không khai phá association rule theo cụm và chưa mở test.

Nguồn: `artifacts/single/plan03a/run/algorithm_grid.parquet`,
`silhouette_by_cluster.csv`, `gmm_posterior_summary.csv`,
`conditional_history_profiles.csv` và `plan04_model_shortlist.json`.
Full grid và diagnostics từng cụm là phụ lục thực nghiệm; bảng kết quả factual
nằm ở mục 29 của `report.md`.

## Plan04B interpretation — 2026-11-29

Both candidates were highly stable under the three initialization-seed comparisons and five shared 80% resamples. GMM tied was somewhat more stable on median ARI/NMI and minimum matched Jaccard, while assigning only 11.8% of validation customers to its smaller component. K-means retained a more balanced 34.9%/65.1% split. The GMM advantage in partition agreement is therefore a trade-off alongside its minority component, not an automatic model preference.

Prefix-history labels diverged from full-history labels for both candidates. At five observed orders, switch rates versus full were 16.6% for K-means and 10.1% for GMM; at ten orders they were 10.8% and 6.5%. Full history is only the chosen reference view, not truth. Prefix changes combine limited observations, cumulative features, and possible behavioral change. The C20 cohort and tested prefixes constrain generalization.

Both technically eligible candidates advance to Plan05 under the frozen policy. The project owner approved exactly both candidates for Plan05; no final model is selected here. These results support a stability comparison for behavioral segmentation and do not establish natural clusters or external business validity.

### Bổ sung history stability: cohort, cụm nhỏ và thước đo

Các so sánh dùng cùng 7.608 khách validation C20, không dùng tỷ trọng của toàn bộ
validation để thay thế. Ở full history, K-means chia 1.965/5.643 khách
(25,83%/74,17%); GMM chia 7.183/425 khách (94,41%/5,59%).
Các nhãn là nhãn của từng model, không có ý nghĩa tương ứng giữa hai model.

So với full history, ARI của K-means tại prefix5/10/20 lần lượt là
0,43683/0,60300/0,76973; NMI là 0,35368/0,47755/0,64600.
GMM có ARI 0,38610/0,53405/0,73453 và NMI 0,25480/0,38607/0,58302.
Mặc dù GMM có exact agreement cao hơn, cả ARI và NMI so với full đều thấp hơn
K-means tại ba prefix này. So với prefix20, ARI prefix5/10 của GMM cũng thấp hơn
(0,51088/0,69081 so với 0,51491/0,71038). Không trộn hai reference này:
switch13,93%/8,52% tại prefix5 là so với prefix20; so với full là16,64%/10,12%.

Exact agreement đếm tỷ lệ khách giữ nhãn và được trọng số bởi quy mô cụm.
ARI đánh giá sự đồng cụm của các cặp khách và hiệu chỉnh agreement kỳ vọng theo
marginal cluster sizes; vì vậy không đồng biến bắt buộc với exact agreement.
GMM có đa số C20 tập trung trong một component, nên agreement tổng thể cao có
thể đi kèm biến động thành phần đáng kể của cụm nhỏ. Không dùng khác biệt ARI
này để suy luận nhân quả hoặc coi hiệu chỉnh là thước đo duy nhất.

Cụ thể, GMM minority full-history có425 khách. Prefix5 giữ363 người và mất62,
nhưng nhận708 người từ cụm lớn, tạo cụm1.071 người. Retention85,41% chỉ trả lời
bao nhiêu thành viên reference còn lại; Jaccard0,32039 tính cả thành viên thêm
vào nên mô tả mức trùng tập thấp hơn nhiều. Prefix10 giữ390 người, nhận463,
retention91,76%, Jaccard0,43919; prefix20 giữ404, nhận211,
retention95,06%, Jaccard0,63522. Do đó, độ ổn định membership của minority
không thể đại diện bằng switch rate toàn cohort. K-means cũng thay đổi quy mô
và thành phần, với Jaccard cụm0 lần lượt0,58369/0,68592/0,80676;
cụm1 là0,78296/0,85881/0,92238. Nhãn cluster0/1 không được matching lại khi
so history vì cùng frozen estimator được áp dụng cho các views.

Bảng đầy đủ ARI/NMI, retention/Jaccard, tỷ trọng từng view và sáu transition
matrices nằm ở report.md mục31.1–31.2; từng hàng transition có tỷ lệ theo hàng
trong CSV. Full history chỉ là reference, không phải ground truth. Prefix
truncation đồng thời thay lượng quan sát, sai số đo và có thể cả hành vi theo
thời gian; kết quả C20 không đại diện tự động cho khách có lịch sử ngắn.

Quyết định sau review: duyệt K-means k2 và GMM tied k2 cho Plan05 để kiểm chứng
hành vi tương lai khi so khách có lượng lịch sử tương tự. Không chọn model
thắng history stability chỉ từ một chỉ số, chưa khóa final model và chưa mở test.

## Plan05 source eligibility — corrected interpretation

Research split và original Instacart eval_set là hai khái niệm khác nhau. Audit xác
nhận30931/30931 research-validation IDs, overlap research test0; metadata eval_set
không chứng minh leakage. Không thay validation population hoặc chia lại split.
Giữ toàn validation cho profiling; future-basket analysis chỉ có thể đánh giá trên
eligible subset có final basket công bố. Đây là hạn chế quan sát outcome, không phải
validation độc lập mới. Báo coverage theo cluster/n_orders, so eligible với toàn cohort,
phân tích conditional và không suy rộng không điều kiện cho người thiếu outcome.
Không impute basket/reorder outcome. Final model chưa khóa và test chưa được phép.

## Plan05 business-validation review

### Question and evidence population

Plan05 asks whether the two previously approved native-H2 behavioral segmentations
show different subsequent basket behavior after holding prior-order volume broadly
comparable. These outputs are behavioral segments; they do not establish natural
clusters, and this is not an out-of-dataset replication. The research-validation
population remained fixed at 30,931 authorized users. All users were profiled from
their prior-derived H2 features and raw-unit aggregates. Future-basket calculations used the 19,637 users
whose authorized Instacart orders had an observed released `eval_set=train` basket.
The remaining 11,294 authorized users had no released basket for these outcomes;
their outcome values were left missing, not treated as zero. Eligibility was nearly
equal across clusters: 63.5% in each K-means group and 63.5% in each GMM group.
This supports a like-for-like comparison of each model's cluster summaries, while
still limiting claims to the observed-basket subset.

The source resolution confirms that the authorized IDs are research validation,
with zero overlap with research test. Original Instacart `eval_set=test` is an
outcome-availability state in these authorized users; it is not the research-test
split. Orders were scoped to the authorized IDs before joins. Prior product unions
were checked against `reordered`; duplicate basket items were rejected; final-order
chronology was required to follow prior history. The audit found no missing
released train baskets, duplicate basket lines, or reordered-flag mismatches.
No research-test users, final basket rows, or outcomes were read.

### Representation and estimates

Both models were loaded from the approved Plan04 shortlist, using native H2 W0
ordered9 and the saved train-fitted scaler. Three upstream features retain their
locked `log1p` transforms. Plan05 made zero clustering fits and zero preprocessing
fits. Native validation Silhouette was 0.2063 for K-means and 0.2718 for GMM; DB
was 1.8766 and 1.7056, and history eta-squared was 0.02089 and 0.02278. These
internal geometric measures are descriptive of different fitted partitions and
do not alone establish better future behavior. The H2 binding has no independent
historical R0/R1 matrices, so Plan05 reports native H2 metrics and does not call
those values R0.

The four primary outcomes were next basket size, next reorder rate, count of new
products relative to the prior union, and recorded days since prior order. The
last measure is capped at 30 and is not uncensored time-to-event. All estimates
use the same eligible users within a model and compare cluster 0 minus cluster 1.
Uncertainty uses 500 paired-user bootstrap draws, seed 5100. Each user is the
resampling unit; orders are not treated as independent samples. The fixed-model
intervals omit model-selection uncertainty, and no multiplicity adjustment is
applied to these descriptive outcome contrasts.

GMM cluster 0 contains 27,279 full-validation profiles; cluster 1 contains 3,652.
In the observed-basket subset their support is 17,312 and 2,325. Across all
prior-order cohorts with overlapping support, GMM cluster 0's next baskets were
6.36–8.67 products larger on average than cluster 1. Its next reorder rate was
10.0–13.6 percentage points lower, and its next new-product count was 1.45–3.80
higher. Bootstrap intervals for those contrasts stayed away from zero in each
cohort. This pattern is consistent with two distinct observed behaviors: a larger
basket, more new products and lower reorder share in cluster 0, and a smaller
basket, fewer new products and higher reorder share in cluster 1. This is a
conditional description; it does not establish a causal mechanism or a business
intervention effect.

The next-gap contrast is less uniform. It differs within the 3–5 and 6–10 history
cohorts, approaches zero in 11–20, and its 95% interval includes zero for 21–50 and
51–99. The 51–99 GMM minority cell has only 46 eligible users. The panel figure
shows the observed cluster0-minus-cluster1 contrasts and paired-user intervals for
all four outcomes and cohorts. The full CSV retains exact support and estimates.

K-means also separated basket size and new-product counts within each history
cohort, but its reorder-rate differences were small: the largest absolute
conditional mean contrast was under four percentage points, with several
cohort-specific intervals including zero. Its validation clusters are more
balanced (10,810/20,121 profiles; eligible 6,849/12,788). Therefore K-means has a
clearer balance advantage, while GMM describes a smaller but still well-supported
behavioral group with a more distinct reorder profile. The GMM minority is not
negligible in the full validation split, but Plan04 history evidence showed lower
minority-cluster Jaccard than majority-cluster Jaccard; that stability caveat
remains material.

### Validation-only recommendation and limits

I recommend GMM tied k=2 as the single final-model candidate for owner review,
because its validation evidence differentiates all three basket-composition and
reordering outcomes within prior-order cohorts, with support above 200 users in
each displayed GMM cell except 51–99 (n=46). The recommendation rests on the
business-outcome contrasts and their uncertainty, not on maximizing Silhouette.
The model's smaller group, weaker minority history-membership stability, and
uncertain high-history gap contrast are trade-offs rather than grounds to claim
universal superiority. If a downstream use prioritizes broader, more even segment
sizes, K-means remains a reasonable alternative; the current evidence favors the
GMM profile only under the observed behavioral-separation objective.

This is a validation-based recommendation, not an immutable lock. It applies only
to the 19,637 observed-basket users, with the measured support and protocol above.
The research test remains untouched. The official lock command requires explicit
test approval and a verified locked test specification; neither was fabricated.
The recommendation and pending-lock record bind the completed validation
manifest and leave `final_model_locked=false` and `test_approved=false`. No
Plan05 test evaluation was run.

Records are at `artifacts/single/plan05/h2_business_validation_v2/validation_final/`:
`validation_model_recommendation.json` contains the one validation-based GMM
candidate; `pending_final_lock_record.json` binds the recommendation to the
completed validation manifest and explicitly states that no final lock or test
approval exists.

## Kết quả cuối — Held-out test và diễn giải phân khúc

### Quyết định mô hình và phép kiểm chứng

Mô hình cuối được chủ dự án chọn trước khi đọc test: GMM covariance tied, k=2,
seed42, H2 W0 nguyên bản. Lựa chọn dựa trên tổng hợp chất lượng phân hoạch,
initialization/resampling stability và khác biệt future outcomes sau phân tầng lịch sử.
GMM không thắng mọi tiêu chí: K-means cân bằng hơn và có một số history-stability
metrics thuận lợi hơn. Các trade-off này được giữ khi khóa model, không xóa bỏ
sau khi thấy test.

Hai gate đã được enforcement: model/source-access lock cho phép chuẩn bị test;
materialized evaluation lock sau đó mới cho predict/scoring một lần. Validation
artifacts gốc được giữ nguyên; metadata extension có lineage và checksums riêng.
Không fit lại model/scaler hoặc chọn lại theo test. Đây là held-out cùng dataset,
không phải validation ngoài tổ chức/thời gian thu thập mới.

### Khả năng duy trì kết quả trên khách chưa dùng để lựa chọn

Trên30.932 test users, Silhouette H2=0,26689 so với0,27176 validation; DB=1,64040
so với1,70565. Hai chỉ số không dịch chuyển cùng hướng; không nên gọi test tốt hơn
hay kém hơn chỉ bằng một số. Cấu trúc phân hoạch có mức chất lượng tương tự về
mặt mô tả. History η² tăng nhẹ0,02278→0,02555; không thể kết luận độc lập với lịch sử.
Tỷ trọng minority11,81%→11,88% gần nhau về mặt mô tả, không phải kiểm định tương đương.
Posterior lớn nhất trung bình0,96630 và entropy0,11858 cũng gần validation; đây là
mixture responsibility, không phải classification accuracy hoặc calibrated certainty.
Tỷ lệ Silhouette âm6,58% vẫn cho thấy có khách nằm gần hoặc chồng lấn phân hoạch.

Ba khác biệt future-basket chính duy trì cùng hướng với validation. Basket lớn hơn
khoảng7,27 sản phẩm, reorder share thấp hơn8,60 điểm phần trăm và thêm khoảng3,01
sản phẩm mới ở cluster0 so với1. Các conditional cohorts cũng giữ hướng này;
không chỉ là khác biệt gộp do số đơn đã quan sát. Tuy vậy, cohorts vẫn là các khoảng
rộng nên không loại mọi history confounding; basket size/reorder/new-product count
liên quan nhau nên không phải ba bằng chứng độc lập hoàn toàn.

Next-gap không có bằng chứng nhất quán trong mọi nhóm: test CI chứa0 ở11–20,
21–50 và51–99; trong nhóm cuối chỉ35 minority users. Không gán hai nhãn dựa trên
nhận định một nhóm luôn mua thường xuyên hơn. Gap ghi nhận bị cap30 ngày,
không phải uncensored time-to-event.

### Hai phân khúc và cách sử dụng có thể cân nhắc

**Cluster0 — Variety-oriented Shoppers (Khách mua sắm đa dạng):**27.256 khách,
88,12% test. Median mean_basket9,67 sản phẩm/đơn lịch sử; expected diversity trong
ba đơn24,03; adjacent Jaccard0,139. Future basket lớn hơn, thêm nhiều sản phẩm
mới và reorder share thấp hơn cluster1, kể cả trong cohorts số đơn tương tự.
Có thể cân nhắc thử nghiệm trải nghiệm khám phá danh mục hoặc gợi ý đa dạng;
đây là giả thuyết sản phẩm cần đánh giá độc lập, không có causal uplift đã chứng minh.
Không thực hiện association mining theo cluster trong nghiên cứu này.

**Cluster1 — Routine-oriented Shoppers (Khách mua sắm theo thói quen):**3.676 khách,
11,88% test. Median mean_basket2,92; expected diversity6,19 và Jaccard0,292.
Future basket nhỏ hơn, ít sản phẩm mới hơn, reorder share cao hơn. Có thể cân nhắc
thử nghiệm hỗ trợ mua lại hoặc danh sách mua quen thuộc; chưa có bằng chứng rằng
can thiệp như vậy tăng doanh thu/retention. Tên mô tả khuynh hướng tổng thể,
không phải mọi khách trong nhóm đều có cùng hành vi.

Raw profiles là mô tả nội tại vì dùng chính feature tạo phân cụm. Đơn tương lai
là evidence khác input, nhưng chỉ quan sát ở19.610/30.932 khách (63,40%). Coverage
hai cụm khá gần63,37%/63,63%, song không chứng minh outcomes thiếu ngẫu nhiên.
Không suy rộng không điều kiện sang11.322 khách thiếu released basket hoặc quần
thể khác dataset. Không impute thiếu thành0.

### Hạn chế và kết luận nghiên cứu

Bootstrap500 customer draws phản ánh fixed-model sampling variation, không gồm
model-selection uncertainty hoặc toàn bộ bất định feature-history measurement;
CI của nhiều contrasts mang tính mô tả, không có multiplicity-adjusted discovery.
Minority nhỏ và membership nhạy với độ dài lịch sử vẫn là hạn chế Plan04,
đặc biệt khách ít đơn. Posterior cao không khắc phục minority-prefix Jaccard thấp.
Kết quả không chứng minh natural clusters, causal mechanisms hoặc business effects.
Hạn chế provenance bridge bytes cũ của Plan02 vẫn được ghi nhận, không bị lock mới
xóa bỏ; downstream bindings/replay và checksum audit là evidence hiện có.

Held-out test duy trì các khác biệt hành vi chính của model đã chọn trước test;
không có model reselection. Kết quả cuối là **behavioral customer segmentation**
với hai nhãn diễn giải đã khóa. Frozen bundle phục vụ inference và PCA map cho demo;
PCA chỉ hiển thị, còn predictions luôn từ9D. Khách mới không làm đổi model/scaler/
projection hay tọa độ khách cũ. Chi tiết factual/comparison và reproducibility nằm
ở report.md33 và artifacts/single/final_stage_v1; demo chưa được xây trong session này.
