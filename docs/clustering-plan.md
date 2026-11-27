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

## 5. Tích hợp Streamlit

Lưu pipeline gồm bộ tiền xử lý và mô hình, kèm thứ tự đặc trưng. Tạo bảng hồ sơ cho demo từ nhãn của chính pipeline đã lưu trên tập dùng để fit lần cuối. Trên thẻ phân khúc khách hàng, cho nhập bốn chỉ số ở đơn vị gốc và đổi tỷ lệ mua lại từ phần trăm về `[0, 1]` trước khi gọi `predict()`. Hiển thị mã cụm, số khách và trung vị cùng Q1–Q3 của từng chỉ số trong cụm. Dùng một hồ sơ mẫu để kiểm tra kết quả qua script và giao diện. [Yêu cầu demo](<Customer Shopping Behavior Mining Specifications.md#4-kết-quả-dự-kiến>)

## 6. Kiểm tra và bàn giao

- Viết logic tổng hợp, mô hình và đánh giá trong package [`instacart_mining`](../src/instacart_mining/). Thêm test cho công thức đặc trưng, cách chia khách và kết quả dự đoán sau khi nạp pipeline.
- Bàn giao bảng so sánh cấu hình, bảng kiểm tra từng đặc trưng, hồ sơ cụm, pipeline đã lưu và thẻ Streamlit. Chuẩn bị bảng 14 dòng minh họa bước chuẩn bị dữ liệu cho phần Phương pháp nghiên cứu. [Yêu cầu báo cáo](<Customer Shopping Behavior Mining Specifications.md#2-mô-tả-bộ-dữ-liệu>)
- Tạo hình từ script, theo quy ước figure của dự án, và xuất PDF vector cùng PNG tối thiểu 300 dpi. Đưa số liệu thực chạy vào [báo cáo](report.md) và ghi lệnh, nguồn, tham số, seed, đường dẫn đầu ra vào [nhật ký thực thi](execution-log.md).
- Chạy `python -m pytest`, `python -m ruff check src tests` và `python -m compileall src` trước khi bàn giao phần triển khai. [Quy ước dự án](../AGENTS.md)
