# Phân cụm khách hàng Instacart

## Tiền xử lý đặc trưng

Dùng `StandardScaler` cho cả bốn đặc trưng tính từ lịch sử `prior` để
đơn vị và độ phân tán ban đầu của từng biến không chi phối khoảng cách Euclid
trong K-means, đồng thời đưa các biến về cùng thang đo khi fit GMM.
Áp dụng `log1p` trước bước chuẩn hóa cho hai biến có đuôi phải rõ. Các quan
sát dưới đây dựa trên mẫu 5.000 khách ở tập huấn luyện.
[Phân phối đặc trưng, Hình 27](docs/customer-embeddings-report.md#phân-phối-bốn-đặc-trưng)

| Đặc trưng | Tiền xử lý phân cụm | Lý do |
|---|---|---|
| `mean_gap` | `StandardScaler` trực tiếp | [Lý do chuẩn hóa trực tiếp](#lý-do-chuẩn-hóa-trực-tiếp-mean_gap) |
| `mean_basket` | `log1p` → `StandardScaler` | Kích thước giỏ trung bình có đuôi phải, với trung vị 9,00 và giá trị lớn nhất 50,77 sản phẩm/đơn trong mẫu. `log1p` nén các giá trị cao để những khách có giỏ rất lớn ít chi phối khoảng cách hơn. |
| `distinct_products` | `log1p` → `StandardScaler` | Số sản phẩm khác nhau có đuôi phải, với trung vị 47 và giá trị lớn nhất 501 sản phẩm trong mẫu. `log1p` giảm ảnh hưởng của các giá trị rất cao. Biến này còn tăng theo số đơn `prior` (Spearman ρ ≈ 0,67), nên đọc kèm `n_orders` khi diễn giải hồ sơ cụm. |
| `reorder_rate` | Đưa tỷ lệ về `[0, 1]` nếu đầu vào là phần trăm, rồi dùng `StandardScaler` trực tiếp | Giữ cách đo tuyến tính theo điểm phần trăm, kể cả hai giá trị hợp lệ 0% và 100%. Trong mẫu, tỷ lệ mua lại có trung vị 50% và 0 điểm ngoài râu boxplot. |

[Tương quan giữa số đơn và số sản phẩm khác nhau](docs/report.md#20-hồ-sơ-hành-vi-theo-khách-hàng)

### Lý do chuẩn hóa trực tiếp `mean_gap`

Dùng `StandardScaler` trực tiếp cho `mean_gap` để chênh lệch 5 ngày có cùng
ảnh hưởng lên khoảng cách phân cụm, dù khách đặt hàng thường xuyên hay thưa
hơn. Ví dụ, từ 5 lên 10 ngày và từ 20 lên 25 ngày đều cách nhau 5 ngày. Nếu
áp dụng `log1p` trước, chênh lệch ở cặp 5–10 ngày sẽ lớn gần 2,8 lần cặp
20–25 ngày trong không gian đặc trưng.

Trong mẫu 5.000 khách, `mean_gap` nằm trong khoảng 0–30 ngày, trung vị khoảng
14,56 ngày và không có điểm ngoài râu boxplot theo quy tắc 1,5 IQR. Vì vậy,
lý do nén đuôi bằng log yếu hơn so với `mean_basket` và `distinct_products`.
[Phân phối bốn đặc trưng](docs/customer-embeddings-report.md#phân-phối-bốn-đặc-trưng)

Nếu mục tiêu kinh doanh là phân biệt kỹ hơn nhóm khách đặt hàng thường xuyên,
`log1p` vẫn hợp lý vì nhấn mạnh khác biệt ở nhóm này. Chuẩn hóa trực tiếp được
chọn để giữ cách diễn giải theo số ngày. Hiệu quả lên kết quả phân cụm vẫn
cần kiểm chứng.

### Cấu hình đã dùng

Bảng đặc trưng phân cụm dùng cấu hình trên. `StandardScaler` được fit trên
tập huấn luyện rồi áp dụng cho cả ba tập.
[Bảng đặc trưng chuẩn hóa](artifacts/customer_clustering_features_scaled.csv) · [Kế hoạch phân cụm](docs/clustering-plan.md#2-chia-tập-và-chuẩn-hóa)

Lần trực quan hóa PCA, t-SNE và UMAP đã áp dụng `log1p` cho cả `mean_gap`,
`mean_basket` và `distinct_products`, rồi chuẩn hóa cả bốn biến.
[Cấu hình trực quan hóa](docs/customer-embeddings-report.md)

## Kết quả khảo sát số cụm K-means

Fit từng cấu hình trên 144.346 khách thuộc `train` từ bảng đặc trưng chuẩn
hóa, với `mean_gap` đi trực tiếp vào `StandardScaler`. Dùng `k-means++`,
thuật toán Lloyd, `n_init=10` và seed 42. Silhouette được tính trên cùng mẫu
5.000 khách thuộc `validation`, lấy không hoàn lại với seed 42.
[Báo cáo kết quả](docs/report.md#khảo-sát-số-cụm-k-means) · [Cấu hình và số khách từng cụm](artifacts/kmeans_search.json)

| Số cụm `k` | Silhouette |
|---:|---:|
| 2 | **0,2842** |
| 3 | 0,2706 |
| 4 | 0,2394 |
| 5 | 0,2393 |
| 6 | 0,2319 |
| 7 | 0,2172 |
| 8 | 0,2183 |

`k=2` có Silhouette cao nhất trong lượt khảo sát. Trên toàn bộ 30.931 khách
`validation`, hai cụm có 13.688 và 17.243 khách, tương ứng 44,25% và 55,75%.

### Hai cụm ở `k=2` có tự nhiên không?

Trên mẫu 5.000 khách `validation`, Silhouette của từng khách có trung vị
0,2998 và Q1–Q3 là 0,1707–0,4089. Có 279 khách (5,58%) đạt điểm dưới 0,
tức là khoảng cách trung bình của họ đến các khách thuộc cụm kia nhỏ hơn
khoảng cách trung bình đến các khách cùng cụm được gán.
[Kết quả kiểm tra Silhouette](docs/report.md#khảo-sát-số-cụm-k-means)

Các số liệu cho thấy phép chia `k=2` có độ tách biệt nhất định. K-means cũng
chia dữ liệu thành hai nhóm khi `k=2` ngay cả với hành vi biến thiên liên
tục. Cần xem hồ sơ mua sắm, độ ổn định của nhãn và mức chồng lấn giữa các
thành phần GMM trước khi kết luận dữ liệu có hai nhóm tự nhiên.

### Silhouette, PCA và hồ sơ cụm

Hai hình dùng cùng 5.000 khách `validation`.

![Biểu đồ Silhouette theo cụm của K-means với k bằng 2 và 3](docs/figures/fig_kmeans_silhouette.png)

*Silhouette theo cụm với `k=2` (A) và `k=3` (B). Đường đứt nét biểu thị
Silhouette trung bình của từng cấu hình.* [PDF vector](docs/figures/fig_kmeans_silhouette.pdf)

![PCA tô màu theo nhãn cụm K-means với k bằng 2 và 3](docs/figures/fig_kmeans_pca.png)

*Cùng một phép chiếu PCA, tô màu và đổi ký hiệu theo nhãn cụm K-means
với `k=2` (A) và `k=3` (B).* [PDF vector](docs/figures/fig_kmeans_pca.pdf)

Bảng hồ sơ dùng toàn bộ 30.931 khách `validation` cho mỗi cấu hình và báo
cáo trung vị cùng Q1–Q3 ở đơn vị gốc. [Hồ sơ cụm CSV](artifacts/kmeans_cluster_profiles.csv) · [Bảng và chú thích hình](docs/report.md#silhouette-pca-và-hồ-sơ-cụm-cho-k-means-k2-và-k3)

## Khảo sát GMM và so sánh với K-means

### Dữ liệu và cấu hình thực chạy

Khảo sát **28 cấu hình GMM**: `k=2–8` × `full`, `tied`, `diag`, `spherical`. Fit trên **144.346 khách train**, từ lịch sử `prior`. Bốn đặc trưng và bước tiền xử lý giữ nguyên như bảng chuẩn hóa ở trên. Chỉ `mean_basket` và `distinct_products` qua `log1p`; `StandardScaler` được fit trên train. **30.931 khách validation** dùng cho số khách từng cụm, hồ sơ và log-likelihood. **30.932 khách test chưa được dùng để đánh giá hoặc chọn mô hình**.

GMM dùng EM, `init_params="kmeans"`, `n_init=5`, `max_iter=300`, `tol=0.001`, `reg_covar=1e-6`, seed **42**. `full`: mỗi thành phần có ma trận hiệp phương sai đầy đủ; `tied`: dùng chung một ma trận đầy đủ; `diag`: mỗi thành phần có ma trận chéo; `spherical`: mỗi thành phần có một phương sai chung cho các chiều. [Tài liệu GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html).

Chạy lại 7 cấu hình K-means với `k-means++`, Lloyd, `n_init=10`, seed 42; Silhouette và số khách từng cụm khớp kết quả trước. Silhouette, Davies–Bouldin (DB) và Calinski–Harabasz (CH) đều được tính trên **cùng 5.000 khách validation**, lấy không hoàn lại bằng `RandomState(42).permutation`, trong không gian **4 đặc trưng đã chuẩn hóa**, không phải tọa độ PCA. GMM được gán nhãn bằng thành phần có posterior lớn nhất.

Silhouette và CH: giá trị cao hơn; DB: giá trị thấp hơn. BIC/AIC chỉ tính cho GMM trên **toàn bộ train**; giá trị thấp hơn. Log-likelihood là trung bình log mật độ tự nhiên trên **toàn bộ validation**; giá trị cao hơn. [Chỉ số phân cụm](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation) · [BIC và GMM](https://scikit-learn.org/stable/modules/mixture.html#selecting-the-number-of-components-in-a-classical-gaussian-mixture-model).

**28/28 cấu hình GMM hội tụ**. Bảng ghi số vòng EM của lần khởi tạo được giữ lại. Đây là một seed thí nghiệm với nhiều lần khởi tạo nội bộ; chưa có phân phối chỉ số qua nhiều seed hoặc khoảng tin cậy.

### Các cấu hình theo hai tiêu chí đã ghi

| Cách lấy cấu hình | Mô hình | Silhouette ↑ | DB ↓ | CH ↑ | Silhouette âm (%) | Cụm nhỏ nhất (%) |
|---|---|---:|---:|---:|---:|---:|
| K-means: Silhouette cao nhất | K-means k=2 | 0,2842 | 1,3874 | 2.259,9 | 5,58 | 44,25 |
| GMM: Silhouette cao nhất | GMM tied k=2 | 0,2961 | 1,3718 | 2.227,9 | 1,80 | 37,32 |
| GMM: BIC thấp nhất | GMM full k=8 | 0,0774 | 1,9130 | 760,2 | 35,42 | 4,76 |

Trong lưới đã chạy, GMM tied k=2 có Silhouette cao nhất của GMM, chênh **0,0118** so với K-means k=2. BIC thấp nhất thuộc GMM full k=8 với **1.331.740,1**; Silhouette của cấu hình đó là **0,0774**. Giá trị k tại BIC nhỏ nhất là biên trên của lưới khảo sát (8); chưa chạy k>8.

### Toàn bộ chỉ số phân hoạch trên cùng mẫu validation

| Thuật toán / hiệp phương sai | k | Silhouette ↑ | DB ↓ | CH ↑ | Silhouette âm (%) | Cụm nhỏ nhất (%) |
|---|---:|---:|---:|---:|---:|---:|
| K-means | 2 | 0,2842 | 1,3874 | 2.259,9 | 5,58 | 44,25 |
| K-means | 3 | 0,2706 | 1,2665 | 2.153,5 | 4,10 | 21,37 |
| K-means | 4 | 0,2394 | 1,3120 | 1.915,2 | 4,14 | 16,12 |
| K-means | 5 | 0,2393 | 1,2120 | 1.824,5 | 2,52 | 14,09 |
| K-means | 6 | 0,2319 | 1,1992 | 1.734,3 | 2,60 | 9,49 |
| K-means | 7 | 0,2172 | 1,2239 | 1.634,1 | 3,56 | 7,82 |
| K-means | 8 | 0,2183 | 1,1718 | 1.556,0 | 4,22 | 6,97 |
| GMM full | 2 | 0,1429 | 2,1427 | 934,9 | 23,34 | 49,32 |
| GMM full | 3 | 0,1391 | 1,8109 | 1.033,6 | 26,32 | 23,73 |
| GMM full | 4 | 0,0879 | 2,0130 | 806,7 | 31,42 | 16,96 |
| GMM full | 5 | 0,1189 | 1,7622 | 1.010,6 | 27,70 | 14,05 |
| GMM full | 6 | 0,1071 | 1,6775 | 958,1 | 30,40 | 8,99 |
| GMM full | 7 | 0,0800 | 1,9003 | 814,0 | 33,44 | 5,69 |
| GMM full | 8 | 0,0774 | 1,9130 | 760,2 | 35,42 | 4,76 |
| GMM tied | 2 | 0,2961 | 1,3718 | 2.227,9 | 1,80 | 37,32 |
| GMM tied | 3 | 0,2029 | 1,4616 | 1.457,4 | 17,82 | 12,85 |
| GMM tied | 4 | 0,1809 | 1,6357 | 1.155,3 | 20,14 | 7,98 |
| GMM tied | 5 | 0,1785 | 1,4363 | 1.206,2 | 21,76 | 7,78 |
| GMM tied | 6 | 0,1657 | 1,4856 | 1.063,8 | 21,68 | 5,31 |
| GMM tied | 7 | 0,1267 | 1,6140 | 947,9 | 26,02 | 2,51 |
| GMM tied | 8 | 0,0999 | 1,8302 | 723,4 | 31,16 | 1,98 |
| GMM diag | 2 | 0,2804 | 1,4252 | 2.164,7 | 7,16 | 42,57 |
| GMM diag | 3 | 0,2479 | 1,3757 | 2.026,0 | 8,28 | 21,38 |
| GMM diag | 4 | 0,1925 | 1,6731 | 1.604,9 | 10,94 | 13,44 |
| GMM diag | 5 | 0,1958 | 1,3460 | 1.584,4 | 13,00 | 12,56 |
| GMM diag | 6 | 0,1965 | 1,2963 | 1.533,0 | 14,92 | 11,45 |
| GMM diag | 7 | 0,1809 | 1,4921 | 1.366,6 | 15,66 | 7,01 |
| GMM diag | 8 | 0,1581 | 1,6993 | 1.190,8 | 18,72 | 5,99 |
| GMM spherical | 2 | 0,2768 | 1,4131 | 2.178,9 | 9,28 | 47,96 |
| GMM spherical | 3 | 0,2684 | 1,2872 | 2.123,1 | 4,94 | 20,79 |
| GMM spherical | 4 | 0,2343 | 1,3484 | 1.839,3 | 5,62 | 14,10 |
| GMM spherical | 5 | 0,2337 | 1,2233 | 1.792,6 | 5,84 | 12,49 |
| GMM spherical | 6 | 0,2250 | 1,2145 | 1.689,8 | 6,82 | 10,91 |
| GMM spherical | 7 | 0,2180 | 1,2213 | 1.618,2 | 3,96 | 7,66 |
| GMM spherical | 8 | 0,2108 | 1,1564 | 1.525,9 | 9,56 | 6,31 |

![Chỉ số phân hoạch và thời gian fit của GMM và K-means](docs/figures/fig_gmm_partition_search.png)

*Hình 30. A: Silhouette; B: Davies–Bouldin; C: Calinski–Harabasz; D: thời gian fit (giây, trục log). A–C dùng cùng 5.000 khách validation. Đường xanh là K-means; bốn kiểu nét/marker màu cam là bốn dạng hiệp phương sai GMM. Mỗi điểm là một lượt fit với số lần khởi tạo đã nêu, không có thanh sai số.* [PDF vector](docs/figures/fig_gmm_partition_search.pdf)

Thời gian fit được đo trong cùng phiên trên Intel Core i5-9400F, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`; không gồm đọc dữ liệu, predict hoặc tính chỉ số. GMM dùng 5 lần khởi tạo, K-means dùng 10; đây là thời gian của các cấu hình thực chạy, chưa phải phép đo với ngân sách tối ưu hóa bằng nhau.

### BIC, AIC, log-likelihood và hội tụ của 28 cấu hình GMM

| Hiệp phương sai | k | BIC train ↓ | AIC train ↓ | Log-likelihood validation ↑ | Vòng EM | Fit (s) |
|---|---:|---:|---:|---:|---:|---:|
| full | 2 | 1.397.004,7 | 1.396.718,2 | -4,8381 | 15 | 4,00 |
| full | 3 | 1.376.925,6 | 1.376.490,9 | -4,7686 | 26 | 9,94 |
| full | 4 | 1.357.838,0 | 1.357.255,1 | -4,7017 | 36 | 15,95 |
| full | 5 | 1.349.099,9 | 1.348.368,8 | -4,6713 | 23 | 15,79 |
| full | 6 | 1.344.418,7 | 1.343.539,4 | -4,6550 | 22 | 14,43 |
| full | 7 | 1.334.932,2 | 1.333.904,7 | -4,6199 | 25 | 20,14 |
| full | 8 | 1.331.740,1 | 1.330.564,3 | -4,6088 | 24 | 27,47 |
| tied | 2 | 1.466.400,0 | 1.466.212,2 | -5,0776 | 6 | 1,62 |
| tied | 3 | 1.435.269,8 | 1.435.032,7 | -4,9705 | 12 | 4,72 |
| tied | 4 | 1.409.191,8 | 1.408.905,3 | -4,8824 | 15 | 6,72 |
| tied | 5 | 1.407.801,0 | 1.407.465,1 | -4,8772 | 12 | 6,01 |
| tied | 6 | 1.396.235,7 | 1.395.850,4 | -4,8384 | 19 | 11,81 |
| tied | 7 | 1.392.633,4 | 1.392.198,7 | -4,8261 | 25 | 15,90 |
| tied | 8 | 1.384.245,9 | 1.383.761,8 | -4,7951 | 41 | 19,32 |
| diag | 2 | 1.547.929,2 | 1.547.761,2 | -5,3638 | 5 | 1,25 |
| diag | 3 | 1.488.213,9 | 1.487.957,0 | -5,1591 | 7 | 1,74 |
| diag | 4 | 1.458.107,4 | 1.457.761,6 | -5,0570 | 15 | 3,37 |
| diag | 5 | 1.446.010,8 | 1.445.576,1 | -5,0163 | 15 | 5,14 |
| diag | 6 | 1.442.918,3 | 1.442.394,7 | -5,0049 | 9 | 4,22 |
| diag | 7 | 1.428.074,7 | 1.427.462,1 | -4,9517 | 12 | 4,91 |
| diag | 8 | 1.420.337,6 | 1.419.636,1 | -4,9251 | 23 | 7,11 |
| spherical | 2 | 1.560.794,9 | 1.560.686,3 | -5,4096 | 4 | 0,92 |
| spherical | 3 | 1.518.420,0 | 1.518.252,0 | -5,2598 | 4 | 1,24 |
| spherical | 4 | 1.505.480,5 | 1.505.253,3 | -5,2187 | 4 | 1,33 |
| spherical | 5 | 1.488.021,6 | 1.487.735,0 | -5,1595 | 4 | 1,69 |
| spherical | 6 | 1.474.314,3 | 1.473.968,5 | -5,1112 | 4 | 2,05 |
| spherical | 7 | 1.465.805,3 | 1.465.400,2 | -5,0846 | 4 | 2,14 |
| spherical | 8 | 1.459.377,7 | 1.458.913,4 | -5,0619 | 5 | 2,57 |

![Tiêu chí mật độ và entropy của GMM](docs/figures/fig_gmm_density_search.png)

*Hình 31. A: BIC train; B: AIC train; C: log-likelihood trung bình trên validation; D: trung vị entropy posterior đã chia cho log(k) trên validation. Kiểu nét và marker phân biệt bốn dạng hiệp phương sai, như Hình 30. Mỗi điểm dùng 144.346 khách train và 30.931 khách validation theo phạm vi chỉ số tương ứng.* [PDF vector](docs/figures/fig_gmm_density_search.pdf)

### Silhouette theo cụm và cùng phép chiếu PCA

![Silhouette và PCA của K-means và GMM](docs/figures/fig_gmm_selected_diagnostics.png)

*Hình 32. A/C: K-means k=2; B/D: GMM tied k=2, lấy theo Silhouette cao nhất trong từng thuật toán. A–B: Silhouette theo khách được sắp xếp trong từng cụm; đường đứt nét là trung bình. C–D: cùng 5.000 khách, cùng tọa độ và giới hạn trục PCA; PCA fit trên train, PC1/PC2 giải thích 48,57%/30,06% phương sai. Mã và màu cụm được định nghĩa riêng cho từng mô hình; cùng mã không khẳng định hai cụm tương ứng.* [PDF vector](docs/figures/fig_gmm_selected_diagnostics.pdf)

| Phân hoạch | Silhouette trung vị [Q1–Q3] | Khách có Silhouette âm / 5.000 | ARI với K-means trên 30.931 khách |
|---|---:|---:|---:|
| K-means k=2 | 0,2998 [0,1707–0,4089] | 279 | 1,0000 |
| GMM tied k=2 | 0,3124 [0,1808–0,4198] | 90 | 0,7415 |
| GMM full k=8 | 0,1002 [-0,0772–0,2488] | 1771 | 0,1354 |

ARI ở bảng trên đo mức khớp giữa hai thuật toán trên cùng khách; chưa phải phép đo độ ổn định qua các lần lấy mẫu hoặc seed.

### Xác suất gán thành phần và entropy posterior

Posterior lớn nhất là `max_j p(j|x)`. Entropy chuẩn hóa là `−Σ p(j|x) log p(j|x) / log(k)`, với `0 log 0 = 0`; giá trị 0 ứng với toàn bộ posterior ở một thành phần và 1 ứng với posterior đều trên k thành phần. Đây là xác suất theo mô hình GMM, chưa được kiểm chuẩn bằng nhãn phân khúc thực.

| Cấu hình GMM | Max posterior trung vị [Q1–Q3] | Entropy chuẩn hóa trung vị [Q1–Q3] |
|---|---:|---:|
| GMM tied k=2 | 0,8648 [0,7067–0,9572] | 0,5715 [0,2550–0,8729] |
| GMM full k=8 | 0,7223 [0,5714–0,8631] | 0,3549 [0,2318–0,4694] |

![Phân phối posterior và entropy của hai cấu hình GMM](docs/figures/fig_gmm_posteriors.png)

*Hình 33. Hàm phân phối tích lũy thực nghiệm trên toàn bộ 30.931 khách validation: A: posterior lớn nhất; B: entropy chuẩn hóa. Đường cam liền: cấu hình GMM lấy theo Silhouette; đường xám đứt: cấu hình lấy theo BIC. Không đặt ngưỡng chắc chắn hoặc mơ hồ.* [PDF vector](docs/figures/fig_gmm_posteriors.pdf)

### Hồ sơ các cụm ở đơn vị gốc

Mỗi cấu hình có 30.931 khách validation. Mỗi chỉ số là **trung vị [Q1–Q3]**, tính từ lịch sử `prior`; tỷ lệ mua lại dùng đơn thứ hai trở đi. Các cụm có mã riêng trong từng mô hình. Không có phép kiểm định giả thuyết hoặc hiệu chỉnh multiple testing trong bảng mô tả này.

**K-means k=2**

| Cụm | Số khách | Tỷ trọng (%) | Khoảng cách (ngày) | Giỏ (sản phẩm/đơn) | Sản phẩm khác nhau | Mua lại (%) | Số đơn prior |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 13.688 | 44,25 | 19,25 [14,33–24,25] | 5,89 [3,74–8,50] | 24 [14–36] | 37,04 [22,19–54,76] | 6 [4–9] |
| 1 | 17.243 | 55,75 | 11,29 [7,72–15,73] | 11,67 [8,64–15,83] | 80 [54–120] | 57,59 [44,00–70,00] | 16 [9–29] |

**GMM tied k=2**

| Cụm | Số khách | Tỷ trọng (%) | Khoảng cách (ngày) | Giỏ (sản phẩm/đơn) | Sản phẩm khác nhau | Mua lại (%) | Số đơn prior |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 11.542 | 37,32 | 20,00 [15,29–25,00] | 5,46 [3,42–8,00] | 21 [13–32] | 35,48 [20,48–53,33] | 5 [4–8] |
| 1 | 19.389 | 62,68 | 11,68 [7,92–16,30] | 11,23 [8,25–15,27] | 73 [49–113] | 56,34 [42,37–69,33] | 14 [8–27] |

**GMM full k=8**

| Cụm | Số khách | Tỷ trọng (%) | Khoảng cách (ngày) | Giỏ (sản phẩm/đơn) | Sản phẩm khác nhau | Mua lại (%) | Số đơn prior |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.640 | 11,77 | 18,00 [12,00–22,00] | 8,00 [5,00–12,50] | 20 [12–30] | 33,33 [17,80–45,45] | 3 [3–4] |
| 1 | 3.188 | 10,31 | 8,86 [6,83–11,37] | 7,46 [4,72–11,60] | 37 [22–59] | 70,00 [62,07–79,74] | 15 [10–24] |
| 2 | 3.958 | 12,80 | 20,67 [17,15–24,75] | 6,00 [4,05–8,43] | 30 [19–42] | 55,77 [46,00–66,67] | 10 [7–15] |
| 3 | 3.559 | 11,51 | 23,20 [20,00–27,33] | 9,50 [6,80–13,25] | 36 [26–50] | 22,73 [14,69–30,61] | 5 [4–6] |
| 4 | 4.176 | 13,50 | 8,14 [6,13–10,30] | 10,21 [7,43–13,92] | 133 [91–185] | 71,33 [63,84–78,38] | 42 [31–56] |
| 5 | 1.473 | 4,76 | 17,75 [12,50–23,83] | 2,33 [1,67–3,10] | 7 [4–10] | 62,50 [50,00–80,00] | 6 [4–8] |
| 6 | 6.788 | 21,95 | 15,46 [12,23–18,73] | 11,76 [8,94–15,82] | 89 [69–119] | 50,00 [40,48–59,72] | 15 [11–21] |
| 7 | 4.149 | 13,41 | 11,25 [8,12–14,00] | 9,40 [6,75–13,00] | 45 [32–63] | 34,78 [24,75–44,39] | 7 [5–9] |

### Artifact và tái lập

[Kết quả đầy đủ JSON](artifacts/gmm_comparison.json) · [Toàn bộ chỉ số CSV](artifacts/gmm_comparison_metrics.csv) · [Hồ sơ cụm CSV](artifacts/gmm_cluster_profiles.csv) · [Nhãn và posterior theo khách validation](artifacts/gmm_validation_assignments.csv) · [Dữ liệu vẽ](artifacts/gmm_comparison_plot_data.csv) · [Metadata hình](docs/gmm_figures_summary.json).

Các mô hình thăm dò được lưu tại `artifacts/kmeans_exploratory.joblib`, `artifacts/gmm_silhouette_exploratory.joblib` và `artifacts/gmm_bic_exploratory.joblib`. Chúng nhận **4 đặc trưng đã chuẩn hóa theo đúng thứ tự**; chưa đóng gói bộ tiền xử lý cho đầu vào đơn vị gốc và chưa phải pipeline triển khai cuối.

SHA-256 của bảng đặc trưng: `ced1f576c58c39dae5141dd27f5cd4291fd77176e2774119338b109cb7a38a29`. Phiên bản: scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.0.6. Thời gian toàn script: **290,3 giây** (gồm fit, tính chỉ số, tổng hợp hồ sơ và ghi artifact; không gồm vẽ hình).

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_gmm_comparison.py
MPLCONFIGDIR=/tmp/instacart-matplotlib .venv/bin/python src/visualize_gmm_comparison.py
```

Các artifact dưới `artifacts/` đang được Git ignore theo cấu hình hiện có.

## Bước tiếp theo

1. **Kiểm tra độ ổn định và vai trò từng biến.** Chốt tỷ lệ lấy mẫu con của
   train, fit lại các cấu hình triển vọng trên năm mẫu con, rồi tính ARI giữa
   các lần chạy trên cùng validation. Sau đó lần lượt bỏ từng đặc trưng và so nhãn.
2. **Chốt cấu hình và đánh giá cuối.** Khóa cấu hình trước khi fit lại bộ tiền xử lý
   và mô hình trên train gộp validation; đánh giá trên test rồi lưu pipeline cho Streamlit.

[Kế hoạch phân cụm](docs/clustering-plan.md#3-khảo-sát-gmm-và-đối-chiếu-với-k-means)
