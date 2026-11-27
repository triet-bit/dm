# Trực quan hồ sơ khách hàng Instacart bằng PCA, t-SNE và UMAP

Báo cáo khảo sát bốn đặc trưng của hồ sơ khách hàng trước bước phân cụm. Ba phép chiếu hai chiều, histogram và boxplot cùng sử dụng một mẫu khách từ tập huấn luyện.

## Dữ liệu và tiền xử lý

Mỗi hồ sơ khách được tính từ lịch sử `prior` trong `data/orders.csv` và `data/order_products__prior.csv`.

| Đặc trưng | Cách tính |
| --- | --- |
| `mean_gap` | Số ngày trung bình giữa các đơn. Giá trị trống ở đơn đầu được bỏ qua. |
| `mean_basket` | Số dòng sản phẩm trung bình mỗi đơn. |
| `distinct_products` | Số mã sản phẩm khác nhau đã mua trong lịch sử `prior`. |
| `reorder_rate` | Tỷ lệ dòng sản phẩm có `reordered = 1` trong các đơn từ đơn thứ hai trở đi. |

206.209 hồ sơ được chia theo `user_id` với tỷ lệ 70/15/15 và seed 42. Tập huấn luyện có **144.346 khách**, tập chọn cấu hình có **30.931 khách** và tập đánh giá cuối có **30.932 khách**. Áp dụng `log1p` cho `mean_gap`, `mean_basket` và `distinct_products`, sau đó fit `StandardScaler` cho cả bốn đặc trưng trên tập huấn luyện.

Cả ba phép chiếu được fit trên cùng mẫu **5.000 khách** chọn ngẫu nhiên không hoàn lại từ tập huấn luyện, với seed lấy mẫu 43. [Thông số lần chạy](customer_embeddings_summary.json)

## Cấu hình phép chiếu

| Phép chiếu | Cấu hình |
| --- | --- |
| PCA | Hai thành phần, SVD toàn phần. |
| t-SNE | Hai chiều, `perplexity=30`, khởi tạo bằng PCA, tối đa 1.000 vòng lặp, seed 42. |
| UMAP | Hai chiều, `n_neighbors=30`, `min_dist=0.1`, khoảng cách Euclid, `compatibility_layout=True`, seed 42. |

## Kết quả trực quan

![Bốn góc nhìn trên cùng mẫu khách từ tập huấn luyện](figures/fig_customer_embeddings.png)

*Hình 26. Mỗi điểm biểu diễn một khách trong cùng mẫu 5.000 khách. A hiển thị hai thành phần chính và tỷ lệ phương sai giải thích. B và C hiển thị tọa độ hai chiều của t-SNE và UMAP. D hiển thị khoảng cách trung bình giữa hai đơn (ngày) và tỷ lệ mua lại (%).* [Bản PDF vector](figures/fig_customer_embeddings.pdf)

- **PCA.** PC1 giải thích **47,32%** phương sai và PC2 giải thích **31,17%**, tổng cộng **78,49%**. Các điểm tập trung thành một vùng dày ở giữa, thưa dần về phía PC2 dương.
- **t-SNE.** Nhiều vùng điểm đậm xen giữa các khoảng thưa.
- **UMAP.** Các điểm trải thành một vùng liền nhau có mật độ thay đổi.
- **Hai chỉ số ở đơn vị gốc.** Trong mẫu, **207 khách** có `mean_gap` bằng **30 ngày** và **77 khách** có tỷ lệ mua lại bằng **0%**.

## Tái lập Hình 26

Chạy lệnh sau từ thư mục gốc dự án.

```bash
MPLCONFIGDIR=/tmp/instacart-matplotlib OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 \
  .venv/bin/python src/visualize_customer_embeddings.py --sample-size 5000
```

Script xuất hình, cấu hình lần chạy, bảng phân tập `artifacts/customer_split.csv` và bảng tọa độ `artifacts/customer_embeddings.csv`. [Script](../src/visualize_customer_embeddings.py) · [Nhật ký lần chạy](execution-log.md#2026-11-24-2015-gmt0700--trực-quan-hồ-sơ-khách-hàng-bằng-pca-t-sne-và-umap)

## Phân phối bốn đặc trưng

Hình 27 dùng cùng **5.000 khách** trong Hình 26 và biểu diễn các đặc trưng ở đơn vị gốc. Mỗi histogram có 30 khoảng bằng nhau trên khoảng giá trị quan sát được. Histogram và boxplot của mỗi đặc trưng dùng chung trục ngang.

![Histogram và boxplot của bốn đặc trưng phân cụm](figures/fig_customer_clustering_feature_distributions.png)

*Hình 27. A–D là histogram theo số khách. E–H là boxplot tương ứng. Hộp trải từ Q1 đến Q3, vạch trong hộp là trung vị và IQR = Q3 − Q1. Râu kéo đến quan sát xa nhất trong phạm vi 1,5 IQR tính từ Q1 hoặc Q3. Chấm xám là các quan sát ngoài râu.* [Bản PDF vector](figures/fig_customer_clustering_feature_distributions.pdf)

| Đặc trưng | Đơn vị | Trung vị | Q1–Q3 | Min–max | Khách ngoài râu |
| --- | --- | ---: | ---: | ---: | ---: |
| `mean_gap` | Ngày | 14,56 | 9,36–20,40 | 0–30 | 0 |
| `mean_basket` | Sản phẩm/đơn | 9,00 | 5,70–13,13 | 1,00–50,77 | 137 |
| `distinct_products` | Sản phẩm | 47 | 25–85 | 1–501 | 272 |
| `reorder_rate` | % | 50,00 | 32,87–64,88 | 0–100 | 0 |

Histogram của `mean_basket` và `distinct_products` có đuôi kéo dài về phía các giá trị cao. [Số liệu phân phối](customer_feature_distributions_summary.json)

### Tái lập Hình 27

Sau khi có bảng mẫu và bảng phân tập từ Hình 26, chạy lệnh sau từ thư mục gốc dự án.

```bash
MPLCONFIGDIR=/tmp/instacart-matplotlib \
  .venv/bin/python src/visualize_customer_feature_distributions.py
```
