# Kế hoạch phân cụm khách hàng Instacart

Mục tiêu là nhận diện các phân khúc khách hàng dựa trên hồ sơ mua sắm tổng hợp từ lịch sử `prior` và xây dựng thẻ Streamlit để gán cụm cho một khách dựa trên hồ sơ đó. Khảo sát **Gaussian Mixture Model (GMM)** làm mô hình chính và dùng kết quả **K-means** làm mốc đối chiếu thực nghiệm. Chọn cấu hình triển khai dựa trên độ tách biệt, độ ổn định và hồ sơ cụm. [Đề bài phần phân cụm](<Customer Shopping Behavior Mining Specifications.md#31-phân-cụm-khách-hàng>)

## 1. Chuẩn bị bảng khách hàng

EDA ghi nhận 206.209 khách, 3.214.874 đơn `prior` và 32.434.489 dòng sản phẩm trong đơn. Sau khi tổng hợp, cả bốn đặc trưng đều có giá trị cho toàn bộ khách. [Thống kê kích thước giỏ](report.md#6-kích-thước-giỏ-hàng) · [Hồ sơ hành vi theo khách hàng](report.md#20-hồ-sơ-hành-vi-theo-khách-hàng)

Đọc `data/orders.csv`, lấy các đơn có `eval_set = prior` và nối với `data/order_products__prior.csv` qua `order_id`. Đọc các cột cần dùng theo từng khối và tham khảo logic tổng hợp sẵn có. Bảng đầu ra có một dòng cho mỗi `user_id`. [Script EDA khách hàng](../src/eda_customers.py)

| Đặc trưng | Cách tính trên lịch sử `prior` | Trung vị | Q1–Q3 |
|---|---|---:|---:|
| `mean_gap` | Trung bình số ngày giữa các đơn. Bỏ giá trị trống ở đơn đầu. | 14,50 ngày | 9,42–20,29 |
| `mean_basket` | Tổng số dòng sản phẩm chia cho số đơn. | 8,93 sản phẩm/đơn | 5,74–13,00 |
| `distinct_products` | Số `product_id` khác nhau mà khách từng mua. | 48 sản phẩm | 25–86 |
| `reorder_rate` | Số dòng có `reordered = 1` chia cho tổng số dòng thuộc đơn thứ hai trở đi. | 50,00% | 33,33–65,52% |

Giữ `n_orders` để đọc hồ sơ cụm. Số đơn theo khách từ 3 đến 99, trung vị 9. `distinct_products` có tương quan Spearman khoảng 0,67 với `n_orders` và 0,68 với `mean_basket`. Đối chiếu cả hai chỉ số khi đọc hồ sơ cụm có số sản phẩm khác nhau cao. [Thống kê và tương quan EDA](report.md#20-hồ-sơ-hành-vi-theo-khách-hàng) · [Ma trận tương quan](report.md#21-nhóm-hành-vi-khách-hàng-phân-vị-tần-suất-và-pca)

Kiểm tra khóa trùng, đơn thiếu dòng sản phẩm và giá trị thiếu. Giá trị 0 ngày là hợp lệ và 30 ngày là mức cao nhất được mã hóa trong dữ liệu gốc. Nếu có giá trị thiếu ngoài trường hợp đơn đầu, ghi số lượng và thống nhất cách xử lý trước khi fit. [EDA khoảng cách giữa các đơn](report.md#5-khoảng-thời-gian-giữa-hai-đơn-liên-tiếp)

## 2. Chia tập và chuẩn hóa

Giao thức đề xuất cần chốt trước khi chạy là chia theo `user_id` thành **70% huấn luyện, 15% chọn cấu hình và 15% đánh giá cuối**, với seed `42`. Mỗi khách chỉ thuộc một tập. Cả ba tập đều lấy từ bảng đặc trưng `prior`. Lưu danh sách `user_id` theo tập để tái lập.

Dùng `log1p` cho `mean_basket` và `distinct_products` theo `config/project.toml`, sau đó dùng `StandardScaler` cho cả bốn đặc trưng. Đưa `mean_gap` tính theo ngày và `reorder_rate` dạng tỷ lệ `[0, 1]` trực tiếp vào bước chuẩn hóa. Fit bộ tiền xử lý trên dữ liệu dùng để huấn luyện tại mỗi lần chạy. Dùng PCA hai chiều để minh họa nhãn cụm sau khi fit và ghi tỷ lệ phương sai giải thích của hai thành phần. [Lý do chọn tiền xử lý](../FINAL.md)

Chạy `.venv/bin/python src/export_customer_clustering_features.py` để tạo [bảng đặc trưng chuẩn hóa](../artifacts/customer_clustering_features_scaled.csv) cho cấu hình trên. Bảng gồm `user_id`, `split` và bốn đặc trưng đã chuẩn hóa. Khi thử các cấu hình phân cụm, đọc lại bảng, lọc `split == "train"` để fit và `split == "validation"` để chọn cấu hình. Truyền bốn cột đặc trưng vào mô hình. Bảng này dùng scaler fit trên 70% khách huấn luyện. Bước fit cuối ở mục 3 dùng scaler fit lại trên tập huấn luyện gộp với tập chọn cấu hình.

## 3. Khảo sát GMM và đối chiếu với K-means

| Thuật toán | Lý do thử | Cấu hình khảo sát |
|---|---|---|
| GMM | Ước lượng xác suất một khách thuộc từng thành phần để xem mức độ rõ ràng của việc gán cụm. | Khảo sát số thành phần và dạng hiệp phương sai. Ghi `n_init`, seed và trạng thái hội tụ. Dùng thành phần có xác suất cao nhất để tính Silhouette và lập hồ sơ cụm. |
| K-means | Gán khách vào tâm gần nhất theo khoảng cách Euclid. Kết quả đã chạy là mốc so sánh. | Đã khảo sát `k = 2–8` với `k-means++`, `n_init=10` và seed 42. |

[Kết quả khảo sát K-means](report.md#khảo-sát-số-cụm-k-means)

- **Độ tách biệt.** Tính Silhouette trên cùng một mẫu ngẫu nhiên không hoàn lại gồm 5.000 khách từ tập chọn cấu hình, với seed cố định. Ghi số khách và tỷ trọng theo cụm để xem điểm tổng hợp đi kèm với phân bổ khách như thế nào.
- **Độ ổn định.** Với các cấu hình triển vọng, đề xuất fit lại trên năm mẫu con của tập huấn luyện với các seed đã ghi. Chốt tỷ lệ lấy mẫu con trước khi chạy và áp dụng cùng tỷ lệ cho mọi cấu hình. Gán nhãn lên cùng nhóm khách thuộc tập chọn cấu hình và tính Adjusted Rand Index (ARI) cho từng cặp lần chạy. Báo cáo trung vị và khoảng Q1–Q3 của ARI.
- **Hồ sơ cụm.** Lập bảng số khách, tỷ trọng, trung vị và Q1–Q3 của bốn đặc trưng cùng `n_orders`. Dùng đơn vị gốc để đối chiếu hành vi giữa các cụm.

Chọn số thành phần và dạng hiệp phương sai của GMM trên tập chọn cấu hình dựa vào cả ba tiêu chí. Sau khi hoàn tất kiểm tra ở bước 4, khóa cấu hình, fit lại pipeline trên tập huấn luyện gộp với tập chọn cấu hình, rồi tính Silhouette và hồ sơ cụm trên tập đánh giá cuối. Dùng một mẫu cố định 5.000 khách trong tập đánh giá cuối để tính Silhouette.

## 4. Kiểm tra ảnh hưởng của từng đặc trưng

Giữ thuật toán, số cụm, cách chia tập và mẫu đánh giá của cấu hình đã chọn. Fit bốn lần trên tập huấn luyện, mỗi lần bỏ một đặc trưng và fit lại bộ tiền xử lý tương ứng. Trên cùng tập chọn cấu hình, dùng ARI để so nhãn của từng lần chạy với nhãn từ mô hình đầy đủ. Có thể tính thêm Silhouette trên cùng không gian bốn đặc trưng đã chuẩn hóa để đối chiếu độ tách biệt của các bộ nhãn trên cùng một thước đo. Khi bỏ `distinct_products`, đối chiếu phân bố `n_orders` giữa các cụm.

### 4.1. Kiểm tra baseline có chủ yếu chia theo một trục

Trước khi mở rộng feature, chạy `src/check_customer_engagement.py` trên baseline bốn biến.
PCA fit trên train; xuất riêng hệ số tạo PC và loading là tương quan feature–PC.
Đọc toàn bộ phổ phương sai, hồ sơ cụm ở đơn vị gốc và `n_orders` ngoài đầu vào clustering.
So nhãn K-means bốn chiều với các khoảng trên PC1: tâm một chiều được fit trên train,
ngưỡng là trung điểm hai tâm liên tiếp. Dùng ARI trên toàn validation và Silhouette trên
cùng 5.000 khách, trong cùng không gian bốn feature đã chuẩn hóa. Đây là phép đối chiếu
với một score một chiều; tên "Customer Engagement" chưa được xác thực bằng phép đo này.

### 4.2. Khi áp dụng bộ feature candidate

Thử candidate **sau chẩn đoán và ablation baseline, trước khi khóa cấu hình và đánh giá test**.
Giữ baseline bốn biến để đối chiếu; tạo từng biến thể feature thay vì ghi đè baseline.
Mục tiêu đã chốt là hướng B với **năm khía cạnh**: nhịp mua, quy mô, đa dạng, lặp lại,
thời điểm và lịch đặt hàng. Danh sách đóng gồm 12 feature tóm tắt, các tỷ lệ theo giờ/mã
ngày và biến bối cảnh; xem bảng mục đích/hành vi cùng công thức trong
[hướng dẫn chọn feature](how-to-decide-feature.md). Nhóm ngành hàng được để lại cho giai
đoạn sau, ngoài phạm vi tính và thử nghiệm hiện tại. Đây là kế hoạch, chưa phải kết quả
thực nghiệm hoặc bộ đầu vào cuối được validation chọn.

Đã chốt hai vector tỷ lệ theo giờ/mã ngày **chỉ dùng profiling**. Mười hai scalar tóm
tắt là candidate clustering; `n_orders` hiện được lưu làm bối cảnh để đọc độ dài hồ sơ.
Quyết định đầu vào trong tập candidate dựa trên mục tiêu, chất lượng đo,
tính bổ sung và kết quả validation; không dựa riêng vào loại biến hoặc tương quan cao.

| Biến/nhóm | Vai trò ban đầu | Phép kiểm tra trước khi chọn làm đầu vào |
|---|---|---|
| `gap_iqr` | Profiling và candidate cho ablation | Q3−Q1 của gap prior hợp lệ; liên hệ với `mean_gap`, số khoảng cách quan sát và mức trần 30 ngày |
| `basket_iqr` | Profiling và candidate cho ablation | Q3−Q1 của số dòng sản phẩm mỗi đơn prior; liên hệ với `mean_basket` và `n_orders` |
| `basket_size_trend` | Profiling và candidate cho ablation | Độ dốc kích thước giỏ theo thứ tự đơn; kiểm tra quan hệ với quy mô giỏ và độ dài lịch sử |
| `recent_reorder_rate`, `basket_jaccard_mean` | Profiling và candidate trong nhóm lặp lại | Recent dùng tối đa 5 đơn prior đủ điều kiện gần nhất; phân biệt mua lại sản phẩm với độ trùng giữa các giỏ liên tiếp |
| Tỷ lệ đơn 9–16 giờ | Profiling và candidate nếu phân khúc cần mô tả thời điểm mua | Số đơn prior có giờ trong [9,16] chia số đơn prior; phân bố giữa khách, độ ổn định và liên hệ với feature cũ |
| Vector 24 tỷ lệ giờ và 7 tỷ lệ mã ngày | Chỉ profiling | Tính/lưu một lần để mô tả cụm; không đưa vào chọn feature hoặc fit K-means/GMM |
| `hour_concentration`, `weekday_concentration` | Profiling và candidate tóm tắt thời điểm | Đọc mức tập trung cùng các vector tỷ lệ để biết giờ/mã ngày nào nổi bật |
| `n_orders` và các mẫu số | Biến bối cảnh | Đối chiếu độ dài hồ sơ và mức phụ thuộc của các thống kê vào số quan sát |

Một biến có thể đồng thời là candidate clustering và feature profiling; chỉ khi được
chọn làm đầu vào nó mới tham gia định nghĩa khoảng cách giữa khách. Tính/lưu bảng feature
một lần; thay tập con đọc cột không cần tổng hợp lại dữ liệu gốc, nhưng vẫn cần fit mô hình.

Đề xuất ablation từng biến trước khi kết hợp: baseline bốn biến; baseline + `gap_iqr`;
baseline + `basket_iqr`; baseline + tỷ lệ đơn 9–16 giờ; baseline + `basket_jaccard_mean`.
Các candidate còn lại lấy từ danh sách đóng sau EDA. Chưa chạy các cấu hình này trong
lần cập nhật.

- Chốt định nghĩa, mẫu số, mức tổng hợp và cửa sổ lịch sử `prior` của từng candidate.
  Biến tích lũy cần được kiểm tra cùng số đơn và độ dài lịch sử quan sát. Tỷ lệ chuẩn hóa
  vẫn cần được kiểm tra mức phụ thuộc vào số quan sát và các feature đang có.
- Thêm từng biến hoặc nhóm có mục đích rõ ràng theo danh sách trên. IQR ở đơn vị gốc
  có thể phụ thuộc mức trung bình; chưa mặc định coi nó là độ biến động tương đối độc lập.
  Với ba đơn prior chỉ có hai khoảng cách hợp lệ; các chỉ số tỷ lệ và IQR phải được đọc
  cùng số quan sát. Không tự đặt ngưỡng loại khách, đổi công thức hoặc xử lý thiếu mới.
- Giữ cùng customer split, seed, dải `k` và mẫu validation. Fit biến đổi/scaler trên
  train; chọn nhóm feature trên validation. Rà tương quan và trọng số theo nhóm để việc
  thêm nhiều biến gần nhau không tự động tăng trọng số cho cùng một hành vi.
- Đối chiếu profile, độ ổn định qua các lần fit và ảnh hưởng của từng nhóm feature.
  Silhouette ở các không gian đầu vào khác nhau được ghi kèm feature list. Trong từng
  ablation, đánh giá cả nhãn cũ và mới trên cùng không gian tham chiếu bốn biến cộng
  candidate đó, đồng thời ghi kết quả trên baseline 4D để mô tả đánh đổi. Không so trực
  tiếp hai điểm Silhouette được đo trên hai không gian khác nhau để kết luận cải thiện;
  cũng không xếp hạng các candidate khác nhau chỉ từ điểm ở từng không gian riêng.
  ARI với baseline đo mức thay đổi nhãn, không tự chứng minh bộ feature mới tốt hơn.
  Khác biệt trên chính biến đã thêm không phải bằng chứng độc lập xác thực phân khúc.
- Khi đã chốt bộ feature, tiền xử lý, thuật toán và `k`, fit lại trên train + validation
  và đánh giá một lần trên test theo bước 3. Không dùng test để chọn candidate.

### 4.3. Thời điểm chốt vai trò và bộ trực quan cần xem

Trước khi fit, chốt những khía cạnh được phép định nghĩa độ giống nhau giữa khách.
Sau EDA, chốt danh sách ngắn và biểu diễn candidate; chưa gọi đó là bộ đầu vào cuối.
Sau thí nghiệm validation trên cả hai thuật toán, khóa feature, tiền xử lý, trọng số,
thuật toán và siêu tham số trước đánh giá test. Biến được chọn làm đầu vào vẫn được
profiling; biến còn lại có thể là profiling-only hoặc bị loại vì chất lượng đo.

Điều kiện xem xét một biến/nhóm đầu vào: có ý nghĩa với mục tiêu phân khúc, công thức
và mẫu số phù hợp, đủ thông tin quan sát, bổ sung hành vi cần phân biệt, và đem lại phân
hoạch có thể tái lập với đánh đổi được trình bày trên validation. Không đặt một ngưỡng
Silhouette/tương quan/ARI tùy ý để tự động chọn. Cần chốt tiêu chí ưu tiên trước lượt
thử chính; ngưỡng hay quy tắc loại khách cần được chủ dự án đồng ý trước khi áp dụng.

| Trực quan | Dữ liệu/encoding cần có | Quyết định được hỗ trợ |
|---|---|---|
| Histogram/ECDF candidate, kèm số quan sát | Một giá trị mỗi khách; tỷ lệ 0/1, giá trị trần và số đơn/gap hợp lệ | Candidate có biến thiên hữu ích, và hồ sơ ít quan sát ảnh hưởng thế nào |
| Heatmap Spearman và hexbin theo cặp | Candidate với bốn biến cũ và `n_orders`; đặc biệt IQR với mean tương ứng | Phát hiện trùng lặp và sự phụ thuộc quy mô; không tự loại chỉ vì một hệ số tương quan |
| Scree plot và loading PCA | Fit train trên bộ biểu diễn đã chốt; cùng tiền xử lý trong so sánh | Mô tả các trục biến thiên; không dùng riêng vị trí trên PCA 2D để chọn/loại feature |
| Profile median/IQR hoặc phân phối theo cụm | Đơn vị gốc; input lẫn biến chưa đưa vào; n và tỷ trọng cụm | Mô tả hành vi, độ chồng lấp, và tính bổ sung; chênh lệch ở input không phải xác thực độc lập |
| Heatmap chuyển cụm baseline → candidate | Cùng khách validation, mã cụm được căn chỉnh khi cần | Nhận diện nhóm khách bị chia/gộp; đổi nhãn chưa đồng nghĩa cải thiện |
| Đồ thị độ ổn định và bảng/chấm metric | ARI qua các lần fit trên cùng khách validation, Silhouette trong không gian chung, tỷ trọng cụm; GMM thêm hội tụ và posterior | Xem độ tái lập, phân bổ khách và đánh đổi giữa cách phân chia |

### 4.4. Thử candidate cho K-means và GMM

EDA, công thức feature, kiểm tra mẫu số và tương quan được làm chung một lần; không phải
lặp lại theo thuật toán. K-means có thể được dùng để thăm dò nhanh, nhưng kết quả yếu
trên K-means chưa đủ loại candidate khỏi GMM vì hai mô hình dùng cấu trúc hình học khác
nhau. GMM còn mô hình hóa covariance; một candidate cũng có thể gây vấn đề riêng về
covariance, hội tụ hoặc cấu trúc tỷ lệ bị ràng buộc.

Đề xuất chạy baseline và cùng danh sách ngắn candidate trên **cả hai thuật toán**, sau
đó khảo sát kỹ các bộ triển vọng. Không cần thử toàn bộ tổ hợp mọi biến; cũng không cần
chạy toàn bộ lưới GMM cho mọi candidate ngay từ đầu. Không tuyên bố bộ tốt nhất theo
K-means là bộ tốt nhất theo GMM nếu chưa đánh giá trên GMM. So thêm ở cùng k để mô tả
ảnh hưởng feature; sau đó cho mỗi thuật toán chọn k trên cùng phạm vi khảo sát.

Phân biệt hai câu hỏi khi báo cáo:

- **So sánh thuật toán:** cùng bộ feature, biểu diễn, scaling/trọng số, tập khách, split
  và không gian đánh giá; cả hai được chọn cấu hình theo giao thức đã chốt. Chọn bộ
  feature chung từ mục tiêu và bằng chứng của cả hai, tránh chỉ tối ưu nó cho K-means.
- **So sánh pipeline tối ưu riêng:** K-means và GMM được phép có bộ feature/tiền xử lý
  khác nhau. Ghi rõ khác biệt; kết quả phản ánh toàn pipeline. Dùng cùng khách và không
  gian tham chiếu đã chốt khi so metric hình học, kèm profile và độ ổn định.

Với GMM, chỉ đối chiếu BIC/AIC và log-likelihood khi mô hình hóa cùng các biến quan sát,
cùng biểu diễn/tiền xử lý và cùng tập khách cho chỉ số tương ứng. Không dùng BIC giữa
các bộ feature khác nhau để chọn bộ đầu vào, và không dùng BIC để xếp hạng với K-means.
Silhouette của nhãn GMM đo độ tách theo khoảng cách được chọn; nó không thay thế đánh
giá likelihood, hội tụ và posterior của GMM.

## 5. Tích hợp Streamlit

Lưu pipeline gồm bộ tiền xử lý và mô hình, kèm thứ tự đặc trưng. Tạo bảng hồ sơ cho demo từ nhãn của chính pipeline đã lưu trên tập dùng để fit lần cuối. Trên thẻ phân khúc khách hàng, cho nhập bốn chỉ số ở đơn vị gốc và đổi tỷ lệ mua lại từ phần trăm về `[0, 1]` trước khi gọi `predict()`. Hiển thị mã cụm, số khách và trung vị cùng Q1–Q3 của từng chỉ số trong cụm. Dùng một hồ sơ mẫu để kiểm tra kết quả qua script và giao diện. [Yêu cầu demo](<Customer Shopping Behavior Mining Specifications.md#4-kết-quả-dự-kiến>)

## 6. Kiểm tra và bàn giao

- Viết logic tổng hợp, mô hình và đánh giá trong package [`instacart_mining`](../src/instacart_mining/). Thêm test cho công thức đặc trưng, cách chia khách và kết quả dự đoán sau khi nạp pipeline.
- Bàn giao bảng so sánh cấu hình, bảng kiểm tra từng đặc trưng, hồ sơ cụm, pipeline đã lưu và thẻ Streamlit. Chuẩn bị bảng 14 dòng minh họa bước chuẩn bị dữ liệu cho phần Phương pháp nghiên cứu. [Yêu cầu báo cáo](<Customer Shopping Behavior Mining Specifications.md#2-mô-tả-bộ-dữ-liệu>)
- Tạo hình từ script, theo quy ước figure của dự án, và xuất PDF vector cùng PNG tối thiểu 300 dpi. Đưa số liệu thực chạy vào [báo cáo](report.md) và ghi lệnh, nguồn, tham số, seed, đường dẫn đầu ra vào [nhật ký thực thi](execution-log.md).
- Chạy `python -m pytest`, `python -m ruff check src tests` và `python -m compileall src` trước khi bàn giao phần triển khai. [Quy ước dự án](../AGENTS.md)
