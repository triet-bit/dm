##### EDA Report — Instacart Market Basket Analysis

Báo cáo này ghi lại kết quả phân tích dữ liệu và đánh giá mô hình trên dữ liệu Instacart.

0. Tổng quan về dataset.
1. Tách `orders.csv` theo `eval_set` và thống kê số lượng.
2. Kiểm tra tỉ lệ missing values trên từng cột của mọi file.
3. Phân phối số đơn hàng trên mỗi khách hàng.
4. Phân phối ngày và giờ đặt hàng.
5. Khoảng thời gian giữa hai đơn liên tiếp.
6. Phân phối kích thước giỏ hàng.
7. Biến động kích thước giỏ qua các đơn liên tiếp.
8. Sản phẩm phổ biến.
9. Nhóm hàng (department/aisle) phổ biến.
10. Phân phối độ phổ biến và long-tail của sản phẩm.
11. Độ đa dạng sản phẩm theo khách hàng.
12. Hành vi mua lại theo sản phẩm, aisle và department.
13. Tần suất mua và xác suất mua lại ở đơn kế tiếp.
14. Recency và xác suất mua lại.
15. Các sản phẩm xuất hiện cùng nhau.
16. Độ phổ biến sản phẩm theo department
17. Sản phẩm được thêm vào giỏ đầu tiên
18. Kích thước giỏ theo ngày và giờ đặt hàng
19. Hồ sơ hành vi theo khách hàng
20. Nhóm hành vi khách hàng (phân vị tần suất và PCA)
21. Tỉ lệ mua lại theo order_number và khoảng cách đơn trước
22. Cặp department cùng xuất hiện trong giỏ
23. Support và lift của cặp sản phẩm
24. Trực quan hồ sơ khách hàng bằng PCA, t-SNE và UMAP.
25. So sánh phong cách mua hàng: 37 lượt fit và hai ablation.
26. File sinh ra.

34. So sánh Apriori và FP-Growth.
35. Bộ luật kết hợp trên toàn bộ đơn `prior`.
36. Đánh giá gợi ý mua kèm.

---

## 0. Tổng quan về dataset

Dữ liệu là bộ Instacart Market Basket Analysis, ghi lại lịch sử đặt hàng tạp hoá trực tuyến của khách hàng Instacart. Dữ liệu đã được ẩn danh: không có thông tin cá nhân của khách, không có giá sản phẩm và không có ngày tháng cụ thể — thời gian chỉ được mô tả bằng thứ tự đơn (`order_number`), ngày trong tuần, giờ trong ngày và số ngày kể từ đơn trước.

Snapshot gốc gồm 6 file CSV trong `data/`:

| File                        | Số dòng    | Số cột | Dung lượng | Mô tả                                                             |
| --------------------------- | ----------:| ------:| ----------:| ----------------------------------------------------------------- |
| `orders.csv`                | 3.421.083  | 7      | 109 MB     | Mỗi dòng là một đơn hàng                                          |
| `order_products__prior.csv` | 32.434.489 | 4      | 578 MB     | Sản phẩm trong các đơn `prior` (mỗi dòng là một cặp đơn–sản phẩm) |
| `order_products__train.csv` | 1.384.617  | 4      | 24,7 MB    | Sản phẩm trong các đơn `train`                                    |
| `products.csv`              | 49.688     | 4      | 2,2 MB     | Danh mục sản phẩm                                                 |
| `aisles.csv`                | 134        | 2      | 2,6 KB     | Danh mục aisle (nhóm hàng chi tiết)                               |
| `departments.csv`           | 21         | 2      | 270 B      | Danh mục department (nhóm hàng lớn)                               |

Số dòng không tính header.

### 0.1. Quy mô bảng và số thực thể

- **Số thực thể**: 49.688 sản phẩm trong `products.csv` (49.677 sản phẩm xuất hiện ít nhất một lần trong `order_products__prior.csv`), 134 aisle và 21 department.
- **Số sản phẩm trong catalog theo department**: personal care 6.563, snacks 6.264, pantry 5.371, beverages 4.365, frozen 4.007, dairy eggs 3.449, household 3.085, canned goods 2.092, dry goods pasta 1.858, produce 1.684, bakery 1.516, deli 1.322, missing 1.258, international 1.139, breakfast 1.115, babies 1.081, alcohol 1.054, pets 972, meat seafood 907, other 548, bulk 38.

![Quy mô bảng và số thực thể](figures/fig_dataset_overview.png)

*Figure 17. A: số dòng của 6 file CSV (thang log). B: số sản phẩm, aisle và department (thang log). C: số sản phẩm trong catalog theo department.*

Nhận xét: 

- `order_products__prior.csv` là bảng lớn nhất (32.434.489 dòng), gấp khoảng 9,5 lần `orders.csv`, nên cần đọc theo chunk hoặc chỉ chọn cột cần thiết khi xử lý.
- Có 11 sản phẩm (49.688 − 49.677) có trong catalog nhưng chưa từng xuất hiện trong đơn `prior`.
- Số sản phẩm trong catalog không tỉ lệ với mức độ được mua: personal care, snacks, pantry có nhiều sản phẩm nhất (5.371 – 6.563), trong khi produce chỉ có 1.684 sản phẩm nhưng chiếm 29,23% số dòng (mục 9).
- Có một department tên `missing` với 1.258 sản phẩm — đây là sản phẩm chưa được phân loại, cần lưu ý khi phân tích theo department.

### 0.2. Mô tả các cột

`orders.csv`

| Cột                      | Kiểu  | Miền giá trị       | Ý nghĩa                                                     |
| ------------------------ | ----- | ------------------ | ----------------------------------------------------------- |
| `order_id`               | int   | 1 – 3.421.083      | Mã đơn hàng (khoá chính)                                    |
| `user_id`                | int   | 1 – 206.209        | Mã khách hàng                                               |
| `eval_set`               | text  | prior, train, test | Tập dữ liệu mà đơn thuộc về                                 |
| `order_number`           | int   | 1 – 100            | Thứ tự đơn của khách (1 = đơn đầu tiên)                     |
| `order_dow`              | int   | 0 – 6              | Ngày trong tuần (mã số, không có nhãn tên ngày)             |
| `order_hour_of_day`      | int   | 0 – 23             | Giờ đặt hàng                                                |
| `days_since_prior_order` | float | 0 – 30, có NaN     | Số ngày kể từ đơn trước; chặn trên ở 30; NaN ở đơn đầu tiên |

`order_products__prior.csv` và `order_products__train.csv` (cùng cấu trúc)

| Cột                 | Kiểu | Miền giá trị                    | Ý nghĩa                                                 |
| ------------------- | ---- | ------------------------------- | ------------------------------------------------------- |
| `order_id`          | int  | tham chiếu `orders`             | Mã đơn hàng                                             |
| `product_id`        | int  | tham chiếu `products`           | Mã sản phẩm                                             |
| `add_to_cart_order` | int  | 1 – 145 (prior), 1 – 80 (train) | Thứ tự sản phẩm được thêm vào giỏ                       |
| `reordered`         | int  | 0 / 1                           | 1 nếu khách đã từng mua sản phẩm này ở một đơn trước đó |

`products.csv`, `aisles.csv`, `departments.csv`

| Bảng          | Cột                                                       | Ý nghĩa                                        |
| ------------- | --------------------------------------------------------- | ---------------------------------------------- |
| `products`    | `product_id`, `product_name`, `aisle_id`, `department_id` | Tên sản phẩm và nhóm hàng mà sản phẩm thuộc về |
| `aisles`      | `aisle_id`, `aisle`                                       | Tên aisle (ví dụ: fresh fruits, yogurt)        |
| `departments` | `department_id`, `department`                             | Tên department (ví dụ: produce, dairy eggs)    |

### 0.3. Quan hệ giữa các bảng

![Sơ đồ cấu trúc bảng](figures/table-schema.png)

*Sơ đồ quan hệ thực thể giữa các bảng trong cơ sở dữ liệu.*

- `orders` là bảng trung tâm; mỗi đơn liên kết với nhiều dòng sản phẩm qua `order_id`.
- `order_products__*` là bảng nối giữa `orders` và `products` (khoá chính ghép `(order_id, product_id)`, không có cặp trùng).
- `products` liên kết với `aisles` qua `aisle_id` và với `departments` qua `department_id`.
- Không có bảng khách hàng riêng: `user_id` chỉ xuất hiện trong `orders`. Cặp `(user_id, order_number)` là duy nhất.
- Mọi `order_id` và `product_id` trong hai bảng `order_products__*` đều tồn tại trong `orders` và `products`.

Sơ đồ đầy đủ (DBML) nằm ở `docs/schema.dbml`, có thể render tại https://dbdiagram.io/d.

### 0.4. Cách chia `eval_set`

- Mỗi khách có lịch sử gồm 3 – 99 đơn `prior` và đúng 1 đơn cuối thuộc `train` hoặc `test`.
- 131.209 khách có đơn cuối thuộc `train`: sản phẩm của đơn này có trong `order_products__train.csv`.
- 75.000 khách có đơn cuối thuộc `test`: sản phẩm của đơn này bị ẩn (không có file `order_products__test`).
- `order_products__prior.csv` chỉ chứa đơn `prior`, `order_products__train.csv` chỉ chứa đơn `train`.

---

## 1. Tách `orders.csv` theo `eval_set`

`orders.csv` có 3.421.083 dòng (chưa tính header), 7 cột:
`order_id, user_id, eval_set, order_number, order_dow, order_hour_of_day, days_since_prior_order`.

Đã tách thành 3 file CSV riêng theo giá trị `eval_set`:

| File                    | `eval_set` | Số đơn hàng   | Tỉ lệ  |
| ----------------------- | ---------- | -------------:| ------:|
| `data/orders_prior.csv` | prior      | 3.214.874     | 93.97% |
| `data/orders_train.csv` | train      | 131.209       | 3.83%  |
| `data/orders_test.csv`  | test       | 75.000        | 2.19%  |
| **Tổng**                |            | **3.421.083** | 100%   |

![Số đơn hàng theo eval_set](figures/fig_eval_split.png)

*Figure 1. Số đơn hàng theo `eval_set` (trục log). `prior` chiếm 94% dữ liệu.*

Nhận xét: `prior` chiếm gần như toàn bộ dữ liệu (94%) — đây là phần lịch sử mua hàng dùng để xây dựng feature. `train` (131.209 đơn) là các đơn cuối *có nhãn* để học/đánh giá; `test` (75.000 đơn) là các đơn cuối *bị ẩn sản phẩm*, chỉ dùng khi nộp Kaggle.

---

## 2. Missing values

Đã quét toàn bộ 6 file (file lớn đọc theo chunk 2 triệu dòng để tiết kiệm RAM).

Kết luận: chỉ có duy nhất 1 cột chứa giá trị thiếu.

| File         | Cột                      | Số dòng   | Missing | Tỉ lệ     |
| ------------ | ------------------------ | ---------:| -------:| ---------:|
| `orders.csv` | `days_since_prior_order` | 3.421.083 | 206.209 | **6.03%** |

Các cột còn lại (toàn bộ `products.csv`, `aisles.csv`, `departments.csv`, `order_products__prior.csv`, `order_products__train.csv`, và các cột khác của `orders.csv`) đều không có missing value.

![Tỉ lệ missing values theo cột](figures/fig_missing.png)

*Figure 2. Tỉ lệ missing theo từng cột (cam = có missing, xanh dương = đầy đủ).*

Giải thích:

- 206.209 giá trị thiếu = đúng số khách hàng trong dataset. `days_since_prior_order` là số ngày kể từ đơn trước, nên đơn đầu tiên của mỗi khách không có đơn trước → luôn là NaN. Đây là structural missing, không phải lỗi dữ liệu.

---

## 3. Phân phối số đơn hàng trên mỗi khách hàng

Thống kê trên 206.209 khách hàng:

| Chỉ số               | Giá trị |
| -------------------- | -------:|
| Số khách hàng        | 206.209 |
| Min                  | 4       |
| Max                  | 100     |
| Mean                 | 16.59   |
| Median               | 10      |
| Q1 (25%)             | 6       |
| Q3 (75%)             | 20      |
| Std                  | 16.65   |
| Mode (phổ biến nhất) | 4       |

![Phân phối số đơn / khách hàng](figures/fig_orders_per_customer.png)

*Figure 3. Phân phối số đơn trên mỗi khách (n = 206.209 khách, `orders.csv`). A: histogram số đơn; B: ECDF với median và Q3.*

Nhận xét:

- Phân phối lệch phải mạnh: phần lớn khách chỉ có ít đơn, một nhóm nhỏ mua rất nhiều lần.
- Giá trị phổ biến nhất là 4 đơn (23.986 khách).
- 21.13% khách có ≤ 5 đơn; 50.68% khách có ≤ 10 đơn; chỉ 5.29% khách có > 50 đơn.
- Cột mốc tại 100 là do dữ liệu bị cắt: có 1,374 khách đạt ít nhất 100 đơn.
- Vì mật độ quan sát mỗi khách rất khác nhau, các đặc trưng hành vi (tần suất, basket size…) nên chuẩn hoá theo số đơn để so sánh công bằng.

---

## 4. Ngày và giờ đặt hàng

Nguồn: `data/orders_prior.csv` — 3.214.874 đơn `prior`.

| Mã ngày       | 0     | 1     | 2     | 3     | 4     | 5     | 6     |
| ------------- | -----:| -----:| -----:| -----:| -----:| -----:| -----:|
| Tỉ lệ đơn (%) | 17.35 | 17.32 | 13.75 | 12.83 | 12.48 | 13.25 | 13.03 |

- Ngày có tỉ lệ đơn cao nhất: mã 0 (17.35%); thấp nhất: mã 4 (12.48%).
- Giờ có tỉ lệ đơn cao nhất: 10 (8.46%); thấp nhất: 3 (0.16%).
- Khung 9–16 giờ chiếm 64.96% số đơn; khung 0–5 giờ chiếm 1.84%.
- Ô (ngày, giờ) có tỉ lệ đơn cao nhất: ngày 1, giờ 10 (1.65%).

Nhận xét: 

- `orders.csv` chỉ encode ngày trong tuần bằng số nguyên 0–6. Nên chưa xác nhận được cụ thể 0-6 tương ứng với ngày bao nhiêu trong tuần.
- Tuy nhiên, khi xét giờ cao điểm của từng ngày, ngày 0 và ngày 6 có đỉnh vào lúc 14 giờ, còn các ngày 1–5 đều có đỉnh vào lúc 10 giờ. Kết hợp với mục 18 (ngày 0 và 6 có giỏ hàng lớn nhất, median 9 item), cũng có khả năng ngày 0 và 6 mới là hai ngày cuối tuần (chủ nhật và thứ 7), còn ngày 1 (thứ 2) đông đơn do khách mua bổ sung đầu tuần. Cần thêm thông tin để kết luận chắc chắn.
- Biểu đồ B cho thấy lượng đơn tăng nhanh từ 6–7 giờ sáng, đạt đỉnh ở 10 giờ (8.46%) và giữ ở mức khoảng 8% cho đến 16 giờ, sau đó giảm dần vào buổi tối. Khung 9–16 giờ chiếm gần 2/3 (64.96%) số đơn.
- Khung đêm khuya 0–5 giờ gần như không có đơn (1.84%); giờ thấp nhất (3 giờ, 0.16%) thấp hơn giờ cao nhất khoảng 53 lần. Khách hàng chủ yếu đặt hàng vào ban ngày.
- Ô có tỉ lệ đơn cao nhất là ngày 1 lúc 10 giờ (1.65%); vùng đậm màu trên biểu đồ C tập trung ở ngày 0, 1 trong khung 9–16 giờ.

![Ngày và giờ đặt hàng](figures/fig_order_timing.png)

*Figure 4. Thời điểm đặt hàng (n = 3.214.874 đơn `prior`). A: tỉ lệ đơn theo mã ngày 0–6. B: tỉ lệ đơn theo giờ 0–23. C: tỉ lệ đơn theo từng ô ngày × giờ.*

---

## 5. Khoảng thời gian giữa hai đơn liên tiếp

`days_since_prior_order` là số ngày kể từ đơn trước. Đơn đầu tiên của mỗi khách không có đơn trước nên trường này là NaN (206.209 đơn), không phải 0.

| Chỉ số                 | Giá trị        |
| ---------------------- | --------------:|
| Đơn `prior`            | 3.214.874      |
| Đơn đầu tiên (NaN)     | 206.209        |
| Chuyển tiếp có giá trị | 3.008.665      |
| Mean                   | 10.71          |
| Median                 | 7              |
| Q1 (25%)               | 4              |
| Q3 (75%)               | 15             |
| Chuyển tiếp 0 ngày     | 64.436 (2.14%) |
| Chuyển tiếp ≤ 7 ngày   | 51.90%         |
| Chuyển tiếp = 30 ngày  | 10.18%         |

Giá trị 0 là hai đơn được đặt trong cùng một ngày, khác với đơn đầu tiên (NaN). 30 là giá trị lớn nhất được mã hoá trong dữ liệu.

![Khoảng thời gian giữa các đơn](figures/fig_days_since_prior.png)

*Figure 5. Phân phối số ngày kể từ đơn trước (n = 3.008.665 chuyển tiếp; loại 206.209 đơn đầu tiên có NaN). Cột cam là 0 ngày; đường nét đứt là median.*

Nhận xét: 

- Có khoảng 64.436 cặp đơn (2.14%) mua trong cùng một ngày
- Phân phối có hai đỉnh rõ rệt: đỉnh ở mốc 7 ngày (10.18%) và đỉnh ở mốc 30 ngày (10.18%). Đỉnh 30 ngày bị phóng đại do 30 là giá trị chặn trên — nó gộp cả những khách quay lại sau hơn 30 ngày.
- Ngoài mốc 7 ngày, biểu đồ còn có các đỉnh nhỏ ở 14 ngày (3.09%), 21 ngày (1.37%) và 28 ngày (0.79%), cho thấy nhiều khách có thói quen mua hàng theo chu kỳ tuần (1, 2, 3 hoặc 4 tuần một lần).
- Hơn một nửa (51.90%) số lần quay lại diễn ra trong vòng 7 ngày; 50% chuyển tiếp nằm trong khoảng 4–15 ngày (Q1–Q3). Mean (10.71) lớn hơn median (7) do đuôi phải kéo dài đến mốc 30.

---

## 6. Kích thước giỏ hàng

Kích thước giỏ = số dòng order–product của một đơn trong `order_products__prior.csv`.

| Chỉ số            | Giá trị    |
| ----------------- | ----------:|
| Số đơn            | 3.214.874  |
| Tổng số item      | 32.434.489 |
| Min               | 1          |
| Max               | 145        |
| Mean              | 10.09      |
| Median            | 8          |
| Q1 (25%)          | 5          |
| Q3 (75%)          | 14         |
| Đơn có 1 item     | 4.88%      |
| Đơn có ≤ 5 item   | 31.14%     |
| Đơn có ≥ 20 item  | 10.93%     |
| Đơn không có item | 0          |

![Phân phối kích thước giỏ](figures/fig_basket_size.png)

*Figure 6. Kích thước giỏ hàng (n = 3.214.874 đơn `prior`). A: histogram số item/đơn, đuôi phải gộp vào mốc 60+; B: ECDF với median và Q3.*
Nhận xét: 

- Phân phối số item trong một đơn lệch phải mạnh: phần lớn khách chỉ có một vài item trong cùng một đơn, rất ít các đơn hàng có item >= 40 (chỉ 0.50%)
- Giá trị phổ biến nhất là 5 item (228.330 đơn, 7.10%), theo sát là 6 item (227.675 đơn, 7.08%)
- Đơn chỉ có một item chiếm 4.88%; 31.14% đơn có <= 5 item; số lượng đơn trên 20 item chỉ chiếm 10.93% 
- Có hơn một nửa (51%) đơn hàng có tối đa 8 item. Ngoài ra, 78% đơn hàng có số item dao động trong khoảng từ 1-14 
- Không có đơn nào không có sản phẩm (không có đơn trống)

---

## 7. Biến động kích thước giỏ qua các đơn liên tiếp

Với mỗi khách, các đơn `prior` được sắp theo `order_number`; biến động giữa hai đơn liên tiếp là `Δ = size(t+1) − size(t)`. Chỉ tính các cặp liên tiếp nằm trong `prior`.

| Chỉ số                 | Giá trị   |
| ---------------------- | ---------:|
| Số cặp đơn liên tiếp   | 3.008.665 |
| Mean \|Δ\| (item)      | 4.72      |
| Median \|Δ\| (item)    | 3         |
| Q3 \|Δ\| (item)        | 6         |
| Cặp không đổi (Δ = 0)  | 10.68%    |
| Cặp tăng (Δ > 0)       | 44.75%    |
| Cặp giảm (Δ < 0)       | 44.57%    |
| Mean Δ                 | 0.02      |
| Tương quan lag-1 (gộp) | 0.5783    |

![Biến động kích thước giỏ](figures/fig_basket_variation.png)

*Figure 7. Biến động kích thước giỏ giữa hai đơn liên tiếp (n = 3.008.665 cặp). A: phân phối |Δ|, đuôi phải gộp vào mốc 20+. B: mật độ số cặp theo kích thước đơn hiện tại và đơn kế tiếp (log-color scale); đường nét đứt là y = x; r là tương quan lag-1 gộp.*

Nhận xét: *cái nầy đo mức độ biến động của đơn hàng*

- Biểu đồ A  lệch phải mạnh, trong đó 10,68% hoàn toàn không thay đổi và 50% chênh lệch nhiều nhất là 3 sản phẩm.
- Sự thay đổi giữa cặp đơn liên tiếp tiếp ổn định với tỉ lệ cặp tăng tương đương với tỉ lệ cặp giảm (44.75% và 44.57%). Điều này cũng thể hiện qua trung bình các giá trị chênh lệch giữa hai đơn là 0.02. 
- Hệ số tương quan thuận (>0) thể hiện hành vi của khách hàng: nếu "Số item ở đơn hiện tại" lớn thì "Số item ở đơn kế tiếp" có xu hướng lớn. Ngược lại, Số item ở đơn hiện tại" nhỏ thì "Số item ở đơn kế tiếp" có xu hướng nhỏ theo. 
- Như trong biểu đồ B, các điểm dữ liệu tập trung dọc quanh đường chéo (đường cam), cho thấy số lượng item ở đơn kế tiếp xấp xỉ với số lượng hiện tại

---

## 8. Sản phẩm phổ biến

Có 49.677 sản phẩm xuất hiện ít nhất một lần trong `order_products__prior.csv`; tổng số dòng order–product là 32.434.489.

| Sản phẩm               | Aisle                      | Số đơn  | Tỉ lệ đơn (%) | Tỉ lệ mua lại (%) |
| ---------------------- | -------------------------- | -------:| -------------:| -----------------:|
| Banana                 | fresh fruits               | 472.565 | 1.46          | 89.97             |
| Bag of Organic Bananas | fresh fruits               | 379.450 | 1.17          | 87.68             |
| Organic Strawberries   | fresh fruits               | 264.683 | 0.82          | 82.93             |
| Organic Baby Spinach   | packaged vegetables fruits | 241.921 | 0.75          | 82.34             |
| Organic Hass Avocado   | fresh fruits               | 213.584 | 0.66          | 84.02             |
| Organic Avocado        | fresh fruits               | 176.815 | 0.55          | 82.93             |
| Large Lemon            | fresh fruits               | 152.657 | 0.47          | 73.64             |
| Strawberries           | fresh fruits               | 142.951 | 0.44          | 74.32             |
| Limes                  | fresh fruits               | 140.627 | 0.43          | 72.54             |
| Organic Whole Milk     | milk                       | 137.905 | 0.43          | 87.62             |

Top 10 sản phẩm chiếm 7.16% tổng số dòng. "Số đơn" là số dòng order–product (mỗi đơn tối đa một dòng cho mỗi sản phẩm); tỉ lệ mua lại tính trên các dòng thuộc đơn `order_number >= 2` (định nghĩa ở mục 12).

![Sản phẩm phổ biến](figures/fig_top_products.png)

*Figure 8. Top 15 sản phẩm theo số đơn chứa sản phẩm (n = 32.434.489 dòng `prior`).*

Nhận xét: 

- Trong top 10, hầu hết là các mặt hàng rau củ, trái cây. 

- 9/10 sản phẩm thuộc nhóm tươi sống (8 sản phẩm thuộc aisle fresh fruits, 1 thuộc packaged vegetables fruits); chỉ có Organic Whole Milk thuộc aisle milk. Ngoài ra, 6/10 sản phẩm là hàng organic.

- Chuối là sản phẩm nổi bật nhất: Banana và Bag of Organic Bananas lần lượt đứng nhất và nhì, cộng lại chiếm 2.63% tổng số dòng.

- Dù top 10 chỉ chiếm 7.16% tổng số dòng, tỉ lệ mua lại của chúng đều rất cao (72.54% – 89.97%), cao hơn tỉ lệ mua lại gộp (63.01%, mục 12). Đây là những mặt hàng thiết yếu được mua lặp lại thường xuyên.

  ---

## 9. Nhóm hàng phổ biến

| Department | Tỉ lệ đơn (%) | Tỉ lệ mua lại (%) |
| ---------- | -------------:| -----------------:|
| produce    | 29.23         | 69.26             |
| dairy eggs | 16.69         | 71.39             |
| snacks     | 8.90          | 61.26             |
| beverages  | 8.29          | 69.69             |
| frozen     | 6.90          | 58.32             |

Hai department lớn nhất (produce và dairy eggs) chiếm 45.92% số dòng. Ở cấp aisle, ba aisle lớn nhất là fresh fruits (11.23%), fresh vegetables (10.54%) và packaged vegetables fruits (5.44%).

![Nhóm hàng phổ biến](figures/fig_top_groups.png)

*Figure 9. A: tỉ lệ đơn theo department (21 nhóm). B: 15 aisle có tỉ lệ đơn cao nhất. Tỉ lệ tính trên 32.434.489 dòng `prior`.*

Nhận xét: 

- Phân bố giữa các department không đồng đều: chỉ riêng produce đã chiếm 29.23% số dòng, gần gấp đôi department đứng thứ hai (dairy eggs, 16.69%). Hai department này cộng lại chiếm gần một nửa (45.92%).
- Từ department thứ 3 trở đi, tỉ lệ giảm nhanh (snacks 8.90%, beverages 8.29%, frozen 6.90%) — biểu đồ A có dạng đuôi dài tương tự như ở cấp sản phẩm.
- Ở cấp aisle, fresh fruits và fresh vegetables cộng lại đã chiếm 21.77% số dòng, khớp với kết quả mục 8 khi phần lớn top sản phẩm là rau củ, trái cây.
- Trong 5 department lớn nhất, frozen có tỉ lệ mua lại thấp nhất (58.32%), còn dairy eggs cao nhất (71.39%).

---

## 10. Phân phối độ phổ biến và long-tail

| Chỉ số                             | Giá trị                   |
| ---------------------------------- | -------------------------:|
| Sản phẩm có ít nhất 1 đơn          | 49.677                    |
| Gini của số đơn theo sản phẩm      | 0.8738                    |
| Top 1% sản phẩm chiếm              | 42.80% số dòng            |
| Top 5% sản phẩm chiếm              | 69.85% số dòng            |
| Top 10% sản phẩm chiếm             | 81.43% số dòng            |
| Top 20% sản phẩm chiếm             | 90.97% số dòng            |
| Số sản phẩm cần để đạt 80% số dòng | 4.538 (9.14% số sản phẩm) |

![Long-tail sản phẩm](figures/fig_popularity_longtail.png)

*Figure 10. A: rank–frequency của số đơn theo sản phẩm (log–log). B: đường Lorenz (sản phẩm xếp giảm dần theo số đơn); đường nét đứt là phân phối đều.*

Nhận xét: 

- Hệ số Gini bằng 0.8738 cho thấy mức độ đóng góp vào tổng giá trị đơn hàng của các sản phẩm là khác nhai. 
- Biểu đồ B có đường Lorenz cong và lệch hẳn với đường phân phối đều (màu cam) càng củng cố thêm lập luận ở trên về sự mất cân bằng này. Chỉ một phần nhỏ sản phẩm đầu danh sách chiếm giữ phần lớn tổng số đơn hàng. 
- Top 1% sản phẩm chiếm tới 42.80% tổng số đơn hàng. Và chỉ cần 9.14% số sản phẩm (4.538 sản phẩm) hoặc top 10% (chiếm 81.43%) đã đóng góp hơn 80% tổng số đơn. Top 20% thậm chí kiểm soát đến 90.97% số đơn. Tức là hãng có một nhóm sản phẩm cốt lõi mang lại doanh thu chính. 
- Dữ liệu có hiệu ứng longtail, thể hiện qua biểu đồ A có đường cong dốc xuống. Phần lớn sản phẩm có số lượng đơn hàng rất thấp. Tổng số sản phẩm có ít nhất 1 đơn là 49.677 nhưng chúng đóng góp rất ít voaf doanh số bán hàng.

---

## 11. Độ đa dạng sản phẩm theo khách hàng

Độ đa dạng = số sản phẩm khác nhau mà một khách đã mua trong các đơn `prior`.

| Chỉ số                                | Giá trị |
| ------------------------------------- | -------:|
| Số khách                              | 206.209 |
| Median số đơn/khách (prior)           | 9       |
| Mean số sản phẩm khác nhau            | 64.54   |
| Median                                | 48      |
| Q1 (25%)                              | 25      |
| Q3 (75%)                              | 86      |
| Min                                   | 1       |
| Max                                   | 726     |
| Median số sản phẩm khác nhau / số đơn | 4.77    |

| Nhóm số đơn (tổng) | Số khách | Median sản phẩm khác nhau | Median sản phẩm khác nhau / đơn tính trong prior |
| ------------------ | --------:| -------------------------:| ------------------------------------------------:|
| 4–10               | 104.513  | 30                        | 6.00                                             |
| 11–25              | 63.671   | 67                        | 4.54                                             |
| 26–50              | 27.115   | 112                       | 3.35                                             |
| 51–100             | 10.910   | 162                       | 2.41                                             |

Bảng theo nhóm số đơn (nhóm theo tổng số đơn của khách = đơn prior + 1 đơn cuối trong train/test; cột divver)

![Đa dạng sản phẩm theo khách](figures/fig_customer_diversity.png)

*Figure 11. Số sản phẩm khác nhau của mỗi khách (n = 206.209 khách). A: histogram, bin rộng 5, giá trị ≥ 300 gộp vào mốc 300+. B: ECDF với median và Q3.*

Nhận xét: 

- Biểu đồ A lệch hẳn sang bên phải, có khoảng 50% số lượng khách hàng có không quá 48 sản phẩm khác nhau trong đơn của họ. Tuy nhiên, vẫn có một nhóm khách hàng có đơn hàng cao, 25% khách có trên 86 sản phẩm khác nhau; và số sản phẩm khác nhua lớn nhất là 726. 

- Nếu tính theo nhóm số đơn từ 4-10 đến 51-100, thì median sản phẩm khác nhau tăng, từ 30 -> 162; nhưng median tỉ lệ sản phẩm khác nhau lại giảm. Những người có càng nhiều đơn, họ mua nhiều mặt hàng hơn, nhưng càng về sau tkhách bắt đầu mua lặp lại những món cũ thay vì thêm món mới vòa giỏ hàng.

---

## 12. Hành vi mua lại theo sản phẩm, aisle và department

Phân tích thói quen tái mua hàng của khách theo 3 cấp độ phân cấp sản phẩm: Sản phẩm -> Nhóm chi tiết -> Ngành hàng

Định nghĩa: `reordered = 1` trên các dòng thuộc đơn có `order_number >= 2`; đơn đầu tiên bị loại vì chưa có lịch sử mua. Tỉ lệ ở cấp nhóm là tổng `reordered` chia tổng số dòng hợp lệ (line-weighted).

| Chỉ số                                   | Giá trị       | Đơn vị / cách hiểu                                                                                    |
| ---------------------------------------- | ------------- | -----------------------------------------------------------------------------------------------------:|
| Tổng số dòng sản phẩm trong `prior`      | 32.434.489    | Tất cả dòng                                                                                           |
| Dòng thuộc đơn từ lần thứ 2 trở đi       | 30.356.421    | Dòng hợp lệ                                                                                           |
| Tỷ lệ mua lại gộp trên dòng hợp lệ       | 63,01%        | Tổng dòng `reordered = 1` / tổng dòng hợp lệ (Trung bình có trọng số theo lượt mua)                   |
| Tỷ lệ mua lại gộp trên toàn bộ dòng      | 58,97%        | Tổng dòng `reordered = 1` / tất cả dòng                                                               |
| Số sản phẩm được phân tích               | 19.389        | Sản phẩm có ≥ 100 dòng hợp lệ ()                                                                      |
| Trung vị tỷ lệ mua lại giữa các sản phẩm | 53,85%        | Tính tỷ lệ mua lại riêng của từng sản phẩm (trên 19,389 sản phẩm có >=100 lượt mua, rồi lấy trung vị) |
| Q1–Q3 tỷ lệ mua lại giữa các sản phẩm    | 41,28%–64,07% | Phân vị giữa các sản phẩm                                                                             |
| Min–Max tỷ lệ mua lại giữa các sản phẩm  | 0,53%–91,43%  | Khoảng giữa các sản phẩm                                                                              |

Nhận xét: 

- Tỷ lệ gộp (63,01%) là trung bình có trọng số theo số dòng, còn 53,85% là trung vị của tỷ lệ từng sản phẩm. Vì tỷ lệ gộp  > Trung vị chứng minh rằng những sản phẩm được mua với số lượng nhiều nhất trong siêu thị cũng chính là những sản phẩm có xu hướng được mua lại lặp lại nhiều nhất. 
- Tỷ lệ mua lại giữa các sản phẩm biến thiên rộng: 50% sản phẩm nằm trong khoảng 41,28%–64,07%, với min–max 0,53%–91,43%.
- Theo department, các nhóm thực phẩm tiêu dùng hằng ngày (dairy eggs, beverages, produce) có tỉ lệ mua lại cao nhất (~70%). Ngược lại, các nhóm ít khi phải mua định kỳ như personal care (34,53%), pantry (37,22%) có tỉ lệ thấp — mức chênh lệch giữa nhóm cao nhất và thấp nhất là khoảng 2 lần.
- Ở cấp aisle, milk dẫn đầu với 82,82%, cho thấy sữa là mặt hàng có tính lặp lại cao nhất (cũng như Organic Reduced Fat Milk và Organic Low Fat Milk nằm trong top sản phẩm).

Theo sản phẩm: các sản phẩm có tỉ lệ mua lại cao nhất (≥ 5.000 dòng hợp lệ) gồm Organic Reduced Fat Milk (90.00%, 33.709 dòng), Banana (89.97%, 443.031 dòng) và Organic Low Fat Milk (89.93%, 7.828 dòng). Trong nhóm 15 sản phẩm có số đơn cao nhất, tỉ lệ mua lại dao động từ 67.69% (Organic Blueberries) đến 89.97% (Banana).

Theo department: cao nhất là dairy eggs (71.39%), beverages (69.69%) và produce (69.26%), những thực phẩm tươi sống, sữa, đồ uống, sử dụng hằng ngày và có chu kỳ sử dụng ngắn; thấp nhất là personal care (34.53%), pantry (37.22%) và international (39.72%), những sản phẩm có chu kỳ sử dụng dài (vài tháng mới hết) or mang tính thử nghiệm ngẫu hứng.

Theo aisle (aisle có ≥ 10.000 dòng hợp lệ): cao nhất là milk (82.82%), water seltzer sparkling water (77.51%) và fresh fruits (76.34%).

Từ đây có thể rút ra các kết luận 

![Mua lại theo sản phẩm](figures/fig_reorder_products.png)

*Figure 12. A: phân phối tỉ lệ mua lại của 19.389 sản phẩm có ≥ 100 dòng hợp lệ. B: 15 sản phẩm có số đơn cao nhất, xếp theo tỉ lệ mua lại.*

![Mua lại theo nhóm hàng](figures/fig_reorder_groups.png)

*Figure 13. A: tỉ lệ mua lại theo 21 department. B: 15 aisle có tỉ lệ mua lại cao nhất trong các aisle có ≥ 10.000 dòng hợp lệ. Tất cả tính trên 30.356.421 dòng thuộc đơn `order_number >= 2`.*

---

## 13. Tần suất mua và xác suất mua lại ở đơn kế tiếp

Mẫu phân tích: 131.209 khách hàng có đơn cuối thuộc tập `train` (đơn ngay sau `prior`, có đầy đủ danh sách sản phẩm để kiểm tra việc mua lại). Với mỗi khách hàng, các sản phẩm đã mua trong `prior` được gom thành các cặp duy nhất `(user_id, product_id)`, đếm số lần mua (`frequency`) và kiểm tra sản phẩm có xuất hiện trong đơn `train` hay không.

| Chỉ số                                                                                                                   | Giá trị    | Đơn vị / cách hiểu                                       |
|:------------------------------------------------------------------------------------------------------------------------ | ----------:|:-------------------------------------------------------- |
| Số khách hàng trong mẫu                                                                                                  | 131.209    | Khách hàng có đơn cuối thuộc `train`                     |
| Số dòng mua trong `prior` của mẫu                                                                                        | 20.641.991 | Tổng dòng order–product trong `prior` của 131.209 khách  |
| Số cặp duy nhất (khách, sản phẩm)                                                                                        | 8.474.661  | Cặp `(user_id, product_id)` phân biệt trong `prior`      |
| Tổng số dòng trong đơn `train`                                                                                           | 1.384.617  | Sản phẩm trong 131.209 đơn `train` (mean 10,55 item/đơn) |
| Số dòng mua lại trong đơn `train`                                                                                        | 828.824    | Sản phẩm trong `train` từng xuất hiện trong `prior`      |
| Tỉ lệ mua lại trong giỏ hàng `train`(Đơn ở train có sản phẩm đã xuất hiện ở trong prior)                                 | 59,86%     | 828.824 dòng mua lại / 1.384.617 dòng đơn `train`        |
| Trung bình sản phẩm mua lại trên mỗi đơn `train` (Trung bình sản phẩm mua lại trên mỗi khách hàng có trong bảng `train`) | 6,32       | 828.824 dòng mua lại / 131.209 đơn `train`               |
| Xác suất mua lại tính trên một cặp (khách, sản phẩm)                                                                     | 9,78%      | 828.824 / 8.474.661 cặp ứng viên                         |

| Số lần đã mua trong `prior` | Số cặp    | Tỉ lệ cặp (%) | Mua lại ở đơn kế tiếp (%) - |
|:--------------------------- | ---------:| -------------:| ---------------------------:|
| 1                           | 5.083.521 | 59,98         | 4,71                        |
| 2                           | 1.402.888 | 16,55         | 10,49                       |
| 3                           | 656.064   | 7,74          | 15,55                       |
| 4                           | 369.656   | 4,36          | 18,70                       |
| 5–9                         | 653.068   | 7,71          | 23,89                       |
| 10–19                       | 237.596   | 2,80          | 33,84                       |
| 20+                         | 71.868    | 0,85          | 48,43                       |

Giải thích bảng: 

- Số lần đã mua trong prior ->Số đơn hàng trong quá khứ mà khách hàng đã từng mua sản phẩm đó.

- Số cặp -> Số lượng cặp (khách, sản phẩm) duy nhất rơi vào nhóm tần suất đó (trên tổng số 8.474.661 cặp).

- Tỉ lệ cặp (%) -> Tỷ trọng của nhóm đó trong lịch sử (Số cặp nhóm đó / 8.474.661).

- Mua lại ở đơn kế tiếp (%) -> Xác suất thực tế: Trong 100 cặp thuộc nhóm này, có bao nhiêu cặp thực sự xuất hiện trong giỏ hàng ở đơn train kế tiếp.

Gần 60% món hàng trong lịch sử chỉ là "mua một lần". Trong khi đó, những sản phẩm được mua thường xuyên (>=5 lần) chỉ chiếm 11.36%, và mua >= 20 lần chiếm 0.85%. Điều này cho thấy, khách hàng thử nghiệm rất nhiều món mới (đồ lạ, khuyến mãi,...), nhưng danh sách các món họ thực sự yêu thích và mua định kỳ chỉ gói gọn trong một nhóm rất nhỏ.

Khi họ mua càng nhiều lần thì khả năng mua lại càng cao. Nhìn vào biểu đồ thấy "Tần suất mua trong quá khứ tăng từ 1 -> 20+ làm xác suất mua cũng tăng theo 10 lần"

![Tần suất mua và mua lại](figures/fig_purchase_frequency_repurchase.png)

*Figure 14. A: phân phối số lần mua của 8.474.661 cặp (khách, sản phẩm). B: xác suất sản phẩm xuất hiện trong đơn `train` theo số lần đã mua trong `prior`. Mẫu: 131.209 khách có đơn `train`; đơn `train` là đơn ngay sau `prior`. (tức là trong cách cặp đã mua K lần ở biểu đồ A, tỉ lệ mua lại ở đơn tiếp theo (train) là bao nhiêu?*

Nhận xét: 

- Biểu đồ A lệch phải mạnh: 59,98% cặp (khách, sản phẩm) chỉ được mua đúng 1 lần, chỉ 11,36% cặp được mua từ 5 lần trở lên.
- Biểu đồ B cho thấy xác suất mua lại ở đơn kế tiếp tăng đều theo số lần đã mua: từ 4,71% (mua 1 lần) lên 48,43% (mua từ 20 lần) - tăng hơn 10 lần. Sản phẩm khách mua càng nhiều lần thì càng có khả năng xuất hiện trong đơn tiếp theo.
- Xác suất mua lại tính trên một cặp chỉ là 9,78%, nhưng 59,86% số dòng trong đơn `train` lại là sản phẩm đã từng mua. Nghĩa là mỗi khách có nhiều sản phẩm trong lịch sử, nhưng mỗi đơn chỉ chọn lại một phần nhỏ (trung bình 6,32 sản phẩm/đơn).
- Số lần đã mua trong `prior` là đặc trưng tiềm năng cho bài toán dự đoán mua lại.

---

## 14. Recency và xác suất mua lại

"Đã bao nhiêu lần đi chợ rồi vị khách này không myua lại món đồ này?" -> Số đơn hàng trôi qua mà món đồ đó vắng mặt trong đơn hàng của khách.

Recency được đo bằng số đơn giữa lần mua cuối trong `prior` và đơn `train`: 0 nghĩa là sản phẩm được mua ở đơn `prior` cuối cùng, 1 nghĩa là có một đơn ở giữa, v.v. Cách đo theo số đơn tránh giới hạn cap 30 ngày của `days_since_prior_order`.

| Chỉ số                    | Giá trị    |
| ------------------------- | ----------:|
| Median recency            | 4 đơn      |
| Mean recency              | 9,52 đơn   |
| Q1 / Q3                   | 1 / 12 đơn |
| Tỉ lệ cặp có recency 0    | 16,04%     |
| Tỉ lệ cặp có recency ≥ 10 | 30,75%     |

Tỷ lệ trong ô = Số cặp xuất hiện trong đơn train * 100 / Tổng số cặp thỏa đồng thời 2 điều kiện Recency và Tần suất  

| Recency (số đơn) | Số cặp    | Tỉ lệ cặp (%) | Mua lại (%) |
|:---------------- | ---------:| -------------:| -----------:|
| 0                | 1.358.988 | 16,04         | 27,92       |
| 1                | 968.287   | 11,43         | 16,20       |
| 2                | 804.176   | 9,49          | 11,07       |
| 3–4              | 1.139.840 | 13,45         | 7,58        |
| 5–9              | 1.597.150 | 18,85         | 4,49        |
| 10–19            | 1.359.405 | 16,04         | 2,37        |
| 20+              | 1.246.815 | 14,71         | 1,05        |

| Recency (số đơn) | Đã mua 1 lần (%) | Đã mua 2–4 lần (%) | Đã mua 5+ lần (%) |
| ---------------- | ----------------:| ------------------:| -----------------:|
| 0                | 13,53            | 30,87              | 49,22             |
| 1                | 8,48             | 19,81              | 34,60             |
| 2                | 6,74             | 14,34              | 26,18             |
| 3–4              | 4,80             | 10,06              | 18,70             |
| 5–9              | 2,99             | 6,19               | 10,99             |
| 10–19            | 1,67             | 3,33               | 5,55              |
| 20+              | 0,80             | 1,45               | 2,31              |

Cột (Tần suất mua lại trong quá khứ): Chia toàn bộ các cặp (khách, sản phẩm) thành 3 nhóm dựa trên số lần đã mua trong pior. 

Hàng (Recency) Khoảng cách từ lần cuối cùng trong prior đến đơn train 

![Recency và mua lại](figures/fig_recency_repurchase.png)

*Figure 15. A: phân phối recency của 8.474.661 cặp. B: xác suất mua lại theo recency, tách theo số lần đã mua trong `prior`. Recency 0 = mua ở đơn `prior` cuối cùng; đơn `train` là đơn kế tiếp.*

Nhận xét: 

- Xác suất mua lại giảm dần khi recency tăng: 27,92% nếu sản phẩm có trong đơn `prior` cuối cùng, giảm còn 16,20% (recency 1), 4,49% (recency 5–9) và chỉ 1,05% khi lần mua cuối cách đó từ 20 đơn trở lên.
- Ở mọi mức recency, nhóm đã mua 5+ lần luôn có xác suất cao hơn nhóm 2–4 lần và nhóm 1 lần (ví dụ ở recency 0: 49,22% so với 30,87% và 13,53%). Như vậy cả tần suất (mục 13) và recency đều ảnh hưởng đến khả năng mua lại.
- Hai thái cực chênh lệch rất lớn: mua 5+ lần và vừa mua ở đơn trước (49,22%) so với chỉ mua 1 lần và cách đây từ 20 đơn (0,80%).
- Phân phối recency khá trải rộng (median 4 đơn, mean 9,52 đơn); 30,75% cặp có recency ≥ 10, tức là nhiều sản phẩm trong lịch sử đã lâu không được mua lại.

---

## 15. Các sản phẩm xuất hiện cùng nhau

Phân tích trên 3.214.874 đơn `prior`, giới hạn ở 300 sản phẩm có số đơn cao nhất (44.850 cặp). Với cặp A, B:

- `support` = số đơn chứa cả A và B / tổng số đơn -> Đo độ phổ biến của các cặp sản phẩm trong toàn bộ hệ thống
- `confidence A→B` = P(B | A) -> Nếu khách đã chọn món A vào giỏ thì xác xuất họ sẽ nhặt thêm món B là bao nhiêu. Và xác suất này không có tính đối xứng, tức là P(B | A) >< P(A | B). Người chọn Bơ thì có tới 30% cơ hội mua Chuối, nhưng mua Chuối thì chỉ có 15% cơ hội mua thêm Bơ. 
- `lift` = support(A, B) / [support(A) × support(B)] = P(B | A)/(P(B)) -> Đo lường mức độ gắn kết thực sự giữa 2 sản phẩm (đã loại trừ độ phổ biến tự nhiên của từng món):
    • Lift = 1: A và B hoàn toàn độc lập (mua A không ảnh hưởng gì đến việc mua B).
    • Lift < 1: A và B triệt tiêu/thay thế nhau (đã mua A thì ít khi mua B, ví dụ sữa chua Vinamilk vs sữa chua TH True Milk).
    • Lift > 1: A và B tương hỗ mạnh (mua A kích thích mua B).

Có 4.677 cặp đạt support ≥ 0,05% số đơn.

**Top cặp theo số đơn cùng xuất hiện**

| Cặp sản phẩm (A + B)                          | Cùng đơn | Support (%) | Conf A→B (%) | Conf B→A (%) | Lift |
| --------------------------------------------- | --------:| -----------:| ------------:| ------------:| ----:|
| Bag of Organic Bananas + Organic Hass Avocado | 62.341   | 1,94        | 16,43        | 29,19        | 2,47 |
| Bag of Organic Bananas + Organic Strawberries | 61.628   | 1,92        | 16,24        | 23,28        | 1,97 |
| Banana + Organic Strawberries                 | 56.156   | 1,75        | 11,88        | 21,22        | 1,44 |
| Banana + Organic Avocado                      | 53.395   | 1,66        | 11,30        | 30,20        | 2,05 |
| Banana + Organic Baby Spinach                 | 51.395   | 1,60        | 10,88        | 21,24        | 1,45 |
| Bag of Organic Bananas + Organic Baby Spinach | 50.372   | 1,57        | 13,28        | 20,82        | 1,76 |
| Banana + Strawberries                         | 41.232   | 1,28        | 8,73         | 28,84        | 1,96 |
| Banana + Large Lemon                          | 40.880   | 1,27        | 8,65         | 26,78        | 1,82 |

**Top cặp theo lift** (support ≥ 0,05%; mỗi sản phẩm tối đa 1 cặp và mỗi aisle tối đa 3 cặp để tránh lặp biến thể)

| Cặp sản phẩm (A + B)                                                                                      | Cùng đơn | Support (%) | Conf A→B (%) | Conf B→A (%) | Lift  |
| --------------------------------------------------------------------------------------------------------- | --------:| -----------:| ------------:| ------------:| -----:|
| Icelandic Style Skyr Blueberry Non-fat Yogurt + Non Fat Raspberry Yogurt                                  | 7.224    | 0,22        | 37,51        | 44,11        | 73,64 |
| Total 2% Lowfat Greek Strained Yogurt With Blueberry + Total 2% Lowfat Greek Strained Yogurt with Peach   | 6.282    | 0,20        | 30,26        | 31,56        | 48,87 |
| Total 2% with Strawberry Lowfat Greek Strained Yogurt + Total 2% Greek Strained Yogurt with Cherry 5.3 oz | 5.401    | 0,17        | 18,07        | 29,93        | 32,19 |
| Peach Pear Flavored Sparkling Water + Sparkling Water Berry                                               | 3.453    | 0,11        | 16,26        | 19,83        | 30,03 |
| Organic Raw Kombucha Gingerade + Trilogy Kombucha Drink                                                   | 2.939    | 0,09        | 14,19        | 17,50        | 27,18 |
| Pineapple Chunks + Mango Chunks                                                                           | 3.467    | 0,11        | 13,90        | 19,59        | 25,24 |
| Organic Whole Strawberries + Frozen Organic Wild Blueberries                                              | 6.763    | 0,21        | 21,51        | 22,61        | 23,12 |
| Orange Bell Pepper + Yellow Bell Pepper                                                                   | 7.124    | 0,22        | 18,18        | 27,98        | 22,96 |

![Các cặp sản phẩm cùng đơn](figures/fig_product_pairs.png)

*Figure 16. A: 15 cặp có số đơn chứa cả hai cao nhất. B: 15 cặp có lift cao nhất sau khi lọc support ≥ 0,05% và giới hạn mỗi sản phẩm/aisle. Số trong ngoặc là support (%). Dữ liệu: 3.214.874 đơn `prior`, 300 sản phẩm phổ biến nhất.*

Nhận xét: 

- Các cặp có số đơn cùng xuất hiện cao nhất đều chứa chuối (Banana hoặc Bag of Organic Bananas) đi kèm một loại rau củ, trái cây phổ biến khác. Lift của các cặp này chỉ ở mức 1,44 – 2,47, tức là chúng xuất hiện cùng nhau chủ yếu do bản thân mỗi sản phẩm đều rất phổ biến.
- Confidence của các cặp này bất đối xứng: Conf B→A luôn cao hơn Conf A→B (ví dụ Organic Hass Avocado → Bag of Organic Bananas là 29,19%, chiều ngược lại chỉ 16,43%), vì chuối xuất hiện trong rất nhiều đơn.
- Ngược lại, các cặp có lift cao nhất (22,96 – 73,64) phần lớn là các biến thể của cùng một loại sản phẩm: sữa chua khác vị, nước có ga khác vị, kombucha, ớt chuông khác màu. Khách hàng thường mua nhiều hương vị của cùng một dòng sản phẩm trong một đơn.
- Tuy nhiên support của các cặp lift cao chỉ khoảng 0,09% – 0,22%, nhỏ hơn rất nhiều so với các cặp phổ biến (1,27% – 1,94%). Cần cân nhắc cả support và lift khi chọn luật kết hợp.

---

## 16. Độ phổ biến sản phẩm theo department

Độ phổ biến của một sản phẩm = số dòng order-product `prior` chứa sản phẩm (tổng 32.434.489 dòng). Chỉ tính 49.677 sản phẩm có ít nhất một dòng; department xếp theo median giảm dần.

| Department      | Số sản phẩm | Median dòng/sản phẩm | Q1 – Q3        | Max     | Dòng của 10% sản phẩm đầu (%) |
| --------------- | -----------:| --------------------:| --------------:| -------:| -----------------------------:|
| produce         | 1.684       | 329,0                | 56,0 – 2.328,8 | 472.565 | 81,23                         |
| dairy eggs      | 3.448       | 206,0                | 44,0 – 932,2   | 137.905 | 72,82                         |
| bulk            | 38          | 188,0                | 70,8 – 776,0   | 10.150  | 63,44                         |
| breakfast       | 1.114       | 136,5                | 34,0 – 560,0   | 26.741  | 62,62                         |
| bakery          | 1.516       | 132,5                | 35,0 – 583,2   | 60.816  | 67,27                         |
| deli            | 1.322       | 115,0                | 32,0 – 476,5   | 71.314  | 73,11                         |
| frozen          | 4.007       | 107,0                | 32,0 – 386,0   | 55.946  | 68,56                         |
| meat seafood    | 907         | 93,0                 | 25,0 – 411,5   | 50.281  | 76,30                         |
| dry goods pasta | 1.858       | 82,0                 | 21,0 – 293,0   | 19.998  | 70,38                         |
| beverages       | 4.363       | 78,0                 | 21,0 – 330,0   | 75.886  | 75,21                         |
| canned goods    | 2.092       | 78,0                 | 20,0 – 288,5   | 38.001  | 74,08                         |
| snacks          | 6.263       | 75,0                 | 22,0 – 303,0   | 24.950  | 69,81                         |
| babies          | 1.081       | 75,0                 | 20,0 – 282,0   | 8.793   | 65,37                         |
| pantry          | 5.370       | 50,0                 | 15,0 – 208,0   | 50.255  | 72,86                         |
| international   | 1.139       | 50,0                 | 15,0 – 168,5   | 10.345  | 66,46                         |
| pets            | 972         | 42,0                 | 16,0 – 118,2   | 1.825   | 48,57                         |
| household       | 3.083       | 41,0                 | 13,0 – 165,0   | 27.864  | 69,64                         |
| alcohol         | 1.054       | 28,0                 | 11,0 – 85,0    | 8.246   | 71,43                         |
| other           | 548         | 23,0                 | 9,0 – 53,2     | 3.976   | 58,88                         |
| personal care   | 6.563       | 22,0                 | 9,0 – 57,0     | 5.941   | 59,39                         |
| missing         | 1.255       | 12,0                 | 6,0 – 28,0     | 8.366   | 73,23                         |

"Dòng 10% sản phẩm đầu (%)" đo Top 10% sản phẩm bán chạy nhất trong ngành hàng đó chiếm bao nhiêu phần trăm tổng số lượt mua của cả ngành hàng. -> Thước đo mức độ tập trung (hiệu ứng Patero)

![Độ phổ biến sản phẩm theo department](figures/fig_department_popularity.png)

*Figure 18. A: số dòng order-product của từng sản phẩm theo department (thang log); chấm xám là 250 sản phẩm lấy ngẫu nhiên (seed 42) mỗi department (toàn bộ nếu ít hơn), đoạn xanh là Q1–Q3 và chấm cam là median tính trên toàn bộ sản phẩm. B: tỉ lệ số dòng của department thuộc 10% sản phẩm có số dòng cao nhất (làm tròn lên).*

Nhận xét: 

- Produce có median số dòng mỗi sản phẩm cao nhất (329), tiếp theo là dairy eggs (206); thấp nhất là personal care (22) và missing (12).
- Personal care là department có nhiều sản phẩm nhất trong catalog (6.563) nhưng median thấp gần nhất. Nhóm này có rất nhiều sản phẩm nhưng mỗi sản phẩm lại ít được mua.
- Ở mọi department, khoảng Q1 – Q3 đều rộng và giá trị max cách xa median nhiều lần (ví dụ produce: median 329, max 472.565 — là Banana), cho thấy hiệu ứng long-tail xuất hiện cả bên trong từng department.
- Biểu đồ B: 10% sản phẩm đầu chiếm từ 48,57% (pets) đến 81,23% (produce) số dòng của department. Hơn 1500 món rau củ khác cộng lại chỉ vhieems chưa đầy 19%. Trừ pets, các department đều có 10% sản phẩm đầu chiếm hơn một nửa số dòng. Tức là thói qun mua đồ cho thú cưng rất đa dạng, không có nhóm sản phẩm nào áp đảo toàn bộ ngành hàng như trường hợp chuối trong quầy hoa quả.

---

## 17. Sản phẩm được thêm vào giỏ đầu tiên

Vị trí đầu tiên là dòng có `~~add_to_cart_order~~ = 1`: 3.214.874 dòng (một dòng mỗi đơn `prior`) trên tổng 32.434.489 dòng.

**Top 15 sản phẩm theo số lần ở vị trí đầu tiên**

| Sản phẩm                   | Số lần ở vị trí 1 | Tổng dòng | Tỉ lệ ở vị trí 1 (%) |
| -------------------------- | -----------------:| ---------:| --------------------:|
| Banana                     | 110.916           | 472.565   | 23,47                |
| Bag of Organic Bananas     | 78.988            | 379.450   | 20,82                |
| Organic Whole Milk         | 30.927            | 137.905   | 22,43                |
| Organic Strawberries       | 27.975            | 264.683   | 10,57                |
| Organic Hass Avocado       | 24.116            | 213.584   | 11,29                |
| Organic Baby Spinach       | 23.543            | 241.921   | 9,73                 |
| Organic Avocado            | 22.398            | 176.815   | 12,67                |
| Spring Water               | 16.822            | 56.087    | 29,99                |
| Strawberries               | 16.366            | 142.951   | 11,45                |
| Organic Raspberries        | 14.393            | 137.057   | 10,50                |
| Sparkling Water Grapefruit | 13.733            | 75.886    | 18,10                |
| Organic Half & Half        | 12.676            | 76.360    | 16,60                |
| Large Lemon                | 12.316            | 152.657   | 8,07                 |
| Soda                       | 11.770            | 35.791    | 32,89                |
| Organic Reduced Fat Milk   | 9.885             | 35.663    | 27,72                |

**Top 15 sản phẩm theo tỉ lệ ở vị trí đầu tiên** (sản phẩm có ≥ 5.000 dòng)

| Sản phẩm                        | Số lần ở vị trí 1 | Tổng dòng | Tỉ lệ ở vị trí 1 (%) |
| ------------------------------- | -----------------:| ---------:| --------------------:|
| Organic Low Fat Milk            | 3.418             | 8.438     | 40,51                |
| Drinking Water                  | 2.176             | 5.403     | 40,27                |
| Vodka                           | 1.945             | 5.475     | 35,53                |
| Mineral Water                   | 2.103             | 5.936     | 35,43                |
| Smartwater                      | 3.983             | 11.504    | 34,62                |
| Soda                            | 11.770            | 35.791    | 32,89                |
| Sparkling Mineral Water         | 5.828             | 18.161    | 32,09                |
| Organic  Whole Milk             | 3.080             | 9.842     | 31,29                |
| Sparkling Water                 | 3.841             | 12.321    | 31,17                |
| 0% Greek Strained Yogurt        | 4.064             | 13.238    | 30,70                |
| Extra Fancy Unsalted Mixed Nuts | 2.961             | 9.709     | 30,50                |
| Zero Calorie Cola               | 2.592             | 8.558     | 30,29                |
| Spring Water                    | 16.822            | 56.087    | 29,99                |
| Reduced Fat 2% Milk             | 5.180             | 17.320    | 29,91                |
| Sweet Kale Salad Mix            | 3.339             | 11.362    | 29,39                |

![Sản phẩm vào giỏ đầu tiên](figures/fig_first_in_cart.png)

*Figure 19. A: 15 sản phẩm có số lần ở vị trí giỏ đầu tiên cao nhất. B: 15 sản phẩm có tỉ lệ dòng ở vị trí giỏ đầu tiên cao nhất trong nhóm ≥ 5.000 dòng. Dữ liệu: 32.434.489 dòng `prior`.*

Nhận xét: 

- Theo số lần, Banana dẫn đầu với 110.916 lần được thêm vào giỏ đầu tiên (23,47% số dòng của nó), theo sau là Bag of Organic Bananas và Organic Whole Milk. Danh sách này khá giống với top sản phẩm phổ biến ở mục 8, do sản phẩm càng phổ biến thì số lần ở vị trí đầu càng nhiều.
- Theo tỉ lệ, đứng đầu là các loại đồ uống (nước uống, nước khoáng, soda, vodka) và sữa — Organic Low Fat Milk và Drinking Water có hơn 40% số lần mua được thêm vào giỏ đầu tiên.
- Một số sản phẩm phổ biến nhưng ít khi được thêm đầu tiên, như Large Lemon (8,07%) hay Organic Baby Spinach (9,73%). Các sản phẩm này thường được thêm vào sau.
- Dữ liệu thứ tự vào giỏ cho thấy sự phân hóa rõ giữa (1) Mặt hàng mục đích/nhu yếu phẩm lên kế hoạch trước (sữa, nước giải khát) - thường kích hoạt giỏ hàng; và (2) Mặt hàng tươi sống bổ sung (chanh, rau gia vị, trái cây phụ) - thường được nhặt ở các bước sau.

## 18. Kích thước giỏ theo ngày và giờ đặt hàng

Kích thước giỏ = số dòng order-product trong đơn; 3.214.874 đơn `prior`, không có đơn thiếu item.

**Theo ngày trong tuần** (mã `order_dow` 0–6)

| order_dow | Số đơn  | Mean  | Median | Q1 – Q3 |
| --------- | -------:| -----:| ------:| -------:|
| 0         | 557.772 | 11,13 | 9      | 5 – 15  |
| 1         | 556.705 | 10,18 | 8      | 5 – 14  |
| 2         | 441.955 | 9,54  | 8      | 4 – 13  |
| 3         | 412.400 | 9,32  | 8      | 4 – 12  |
| 4         | 401.212 | 9,44  | 8      | 4 – 13  |
| 5         | 425.982 | 9,88  | 8      | 4 – 13  |
| 6         | 418.848 | 10,74 | 9      | 5 – 15  |

**Theo giờ trong ngày** (`order_hour_of_day`)

| Giờ | Số đơn  | Mean  | Median | Q1 – Q3 |
| --- | -------:| -----:| ------:| -------:|
| 0   | 21.372  | 10,24 | 8      | 5 – 14  |
| 1   | 11.596  | 9,98  | 8      | 4 – 13  |
| 2   | 7.070   | 9,82  | 8      | 4 – 13  |
| 3   | 5.120   | 10,02 | 8      | 4 – 13  |
| 4   | 5.175   | 10,30 | 8      | 4 – 14  |
| 5   | 8.972   | 9,82  | 8      | 4 – 13  |
| 6   | 28.792  | 10,10 | 8      | 4 – 14  |
| 7   | 86.656  | 10,29 | 8      | 5 – 14  |
| 8   | 168.321 | 10,22 | 8      | 5 – 14  |
| 9   | 243.496 | 10,09 | 8      | 4 – 14  |
| 10  | 271.885 | 10,17 | 8      | 5 – 14  |
| 11  | 268.006 | 10,22 | 8      | 5 – 14  |
| 12  | 256.206 | 10,23 | 8      | 5 – 14  |
| 13  | 261.174 | 10,20 | 8      | 5 – 14  |
| 14  | 265.556 | 10,14 | 8      | 5 – 14  |
| 15  | 266.132 | 10,01 | 8      | 5 – 13  |
| 16  | 255.949 | 9,91  | 8      | 5 – 13  |
| 17  | 214.080 | 9,76  | 8      | 5 – 13  |
| 18  | 170.998 | 9,58  | 8      | 5 – 13  |
| 19  | 131.620 | 9,57  | 8      | 5 – 13  |
| 20  | 98.109  | 9,96  | 8      | 5 – 13  |
| 21  | 73.436  | 10,84 | 9      | 5 – 15  |
| 22  | 57.540  | 11,03 | 9      | 5 – 15  |
| 23  | 37.613  | 10,70 | 9      | 5 – 14  |

![Kích thước giỏ theo thời điểm](figures/fig_basket_by_time.png)

*Figure 20. Kích thước giỏ (số item/đơn) theo ngày trong tuần (A) và giờ trong ngày (B). Chấm xanh: median; đoạn: Q1–Q3; thoi cam: mean. n = 3.214.874 đơn `prior`.*

Nhận xét: 

- Theo ngày, ngày 0 có giỏ lớn nhất (mean 11,13, median 9), tiếp theo là ngày 6 (mean 10,74, median 9). Các ngày 2–4 có giỏ nhỏ nhất (mean 9,32 – 9,54, median 8).
- Theo giờ, median gần như cố định ở 8 item trong suốt cả ngày. Khung 21–23 giờ có giỏ lớn hơn một chút (mean 10,70 – 11,03, median 9), còn khung 17–19 giờ có giỏ nhỏ nhất (mean 9,57 – 9,76).
- Nhìn chung, mức chênh lệch kích thước giỏ theo thời điểm khá nhỏ (khoảng 1–2 item); thời điểm đặt hàng ảnh hưởng đến số lượng đơn (mục 4) nhiều hơn là đến số item trong mỗi đơn.
- Các khung 0–5 giờ có rất ít đơn (5.120 – 21.372 đơn), nên số liệu ở các khung này kém ổn định hơn.

---

## 19. Hồ sơ hành vi theo khách hàng

n = 206.209 khách (không khách nào thiếu giá trị), tính trên đơn `prior`. Tỉ lệ mua lại của khách = số dòng `reordered = 1` / số dòng của các đơn có `order_number ≥ 2`; giỏ trung bình = tổng item / số đơn `prior`; số ngày giữa hai đơn là mean của `days_since_prior_order` (bỏ NaN của đơn đầu).

| Chỉ số                          | Median | Q1 – Q3       | Mean  | Min  | Max    |
| ------------------------------- | ------:| -------------:| -----:| ----:| ------:|
| Số đơn `prior`                  | 9      | 5 – 19        | 16    | 3    | 99     |
| Số sản phẩm khác nhau           | 48     | 25 – 86       | 65    | 1    | 726    |
| Số item trung bình mỗi đơn      | 8,93   | 5,74 – 13,00  | 9,95  | 1,00 | 70,25  |
| Tỉ lệ mua lại (%)               | 50,00  | 33,33 – 65,52 | 48,98 | 0,00 | 100,00 |
| Số ngày trung bình giữa hai đơn | 14,50  | 9,42 – 20,29  | 15,21 | 0,00 | 30,00  |

Tương quan Spearman giữa số đơn `prior` và số sản phẩm khác nhau: ρ = 0,6736 (n = 206.209 khách).

**Số sản phẩm khác nhau theo nhóm số đơn `prior`**

| Số đơn `prior` | Số khách | Median sản phẩm khác nhau | Mean   |
| -------------- | --------:| -------------------------:| ------:|
| 4-5            | 35.755   | 28                        | 30,96  |
| 6-8            | 35.740   | 39                        | 42,58  |
| 9-12           | 30.035   | 53                        | 56,57  |
| 13-20          | 32.883   | 71                        | 75,23  |
| 21-35          | 26.118   | 98                        | 102,99 |
| 36-60          | 15.427   | 132                       | 138,37 |
| 61-100         | 6.265    | 175                       | 181,14 |

![Hồ sơ khách hàng](figures/fig_customer_profile.png)

*Figure 21. A: mật độ khách theo số đơn `prior` và số sản phẩm khác nhau (thang log, hexbin, màu = số khách thang log); đường cam là median theo nhóm số đơn. B: phân phối số item trung bình mỗi đơn, giá trị ≥ 40 gộp vào cột cuối; đường nét đứt là median. C: phân phối tỉ lệ mua lại của khách. n = 206.209 khách.*

Nhận xét: 

- Một khách điển hình (median) có 9 đơn `prior`, mua 48 sản phẩm khác nhau, khoảng 8,93 item mỗi đơn, mua lại 50% và đặt đơn cách nhau khoảng 14,5 ngày.
- Biểu đồ A: số sản phẩm khác nhau tăng theo số đơn (Spearman ρ = 0,6736), nhưng tốc độ tăng chậm dần. Từ nhóm 4-5 đơn đến nhóm 61-100 đơn, số đơn tăng khoảng 15–20 lần nhưng median sản phẩm khác nhau chỉ tăng khoảng 6 lần (28 → 175). Khách càng mua nhiều thì càng lặp lại các sản phẩm quen thuộc (khớp với mục 11).
- Biểu đồ B lệch phải, tương tự phân phối kích thước giỏ ở mục 6: 50% khách có trung bình 5,74 – 13,00 item mỗi đơn (Q1 – Q3), và 56,15% khách nằm trong khoảng 5 – 13 item.
- Biểu đồ C có dạng gần đối xứng quanh 50%, nhưng có hai cột nhô lên ở 0% (1,48% khách) và 100% (0,47% khách) - là những khách không bao giờ mua lại hoặc luôn mua lại sản phẩm cũ.

---

## 20. Nhóm hành vi khách hàng (phân vị tần suất và PCA)

Khách hàng Instacart có thể được phân thành những nhóm hành vi nào, và không gian hành vi của họ có tạo thành các cụm tách biệt không?

Hành vi của người dùng được định hình bởi 4 câu hỏi cốt lõi tương ứng với 4 đặc trưng:
1. *Bao lâu khách hàng đi chợ một lần?* — `mean_gap` (số ngày trung bình giữa hai đơn, đo nhịp độ).
2. *Mỗi lần đi chợ mua nhiều hay ít đồ?* — `mean_basket` (kích thước giỏ TB, đại diện quy mô tiêu dùng).
3. *Khách thích khám phá nhiều món lạ hay chỉ quanh quẩn vài món?* — `distinct_products` (số sản phẩm khác nhau).
4. *Khách có thói quen mua lại đồ cũ hay đổi món mới?* — `reorder_rate` (tỉ lệ mua lại, đo độ trung thành).

Biến đổi: `log1p` cho `mean_gap`, `mean_basket`, `distinct_products`, sau đó z-score cả bốn đặc trưng (n = 206.209 khách). Nhóm = tertile của `mean_gap`; không dùng clustering. PCA tính bằng SVD trên toàn bộ khách; scatter vẽ 6.000 khách lấy ngẫu nhiên (seed 42).

| Nhóm (tertile mean_gap) | Số khách | Khoảng mean_gap (ngày) | Median số đơn | Median mean_gap | Median giỏ TB | Median sản phẩm khác nhau | Median tỉ lệ mua lại (%) |
| ----------------------- | --------:| ----------------------:| -------------:| ---------------:| -------------:| -------------------------:| ------------------------:|
| Gap ngắn                | 68.746   | 0,00 – 11,07           | 22            | 7,74            | 9,00          | 73                        | 61,54                    |
| Gap vừa                 | 68.874   | 11,07 – 18,20          | 11            | 14,50           | 9,00          | 52                        | 50,00                    |
| Gap dài                 | 68.589   | 18,21 – 30,00          | 6             | 22,71           | 8,64          | 33                        | 39,37                    |

**Tương quan Spearman giữa các đặc trưng**

|                   | mean_gap | mean_basket | distinct_products | reorder_rate |
| ----------------- | --------:| -----------:| -----------------:| ------------:|
| mean_gap          | 1,00     | -0,04       | -0,38             | -0,37        |
| mean_basket       | -0,04    | 1,00        | 0,68              | 0,08         |
| distinct_products | -0,38    | 0,68        | 1,00              | 0,22         |
| reorder_rate      | -0,37    | 0,08        | 0,22              | 1,00         |

PCA: phương sai giải thích PC1–PC4 = 47,88%, 30,39%, 16,64%, 5,09%.

| Đặc trưng         | Tải trọng PC1 | Tải trọng PC2 |
| ----------------- | -------------:| -------------:|
| mean_gap          | -0,400        | 0,567         |
| mean_basket       | 0,558         | 0,491         |
| distinct_products | 0,657         | 0,224         |
| reorder_rate      | 0,313         | -0,622        |

![Nhóm hành vi khách hàng](figures/fig_customer_segments.png)

*Figure 22. A: PCA 2D của bốn đặc trưng đã chuẩn hoá, màu theo tertile `mean_gap` (xanh dương: khoảng cách ngắn, xanh lá: vừa, cam: dài); mũi tên là tải trọng PC1–PC2 nhân hệ số 2,6. B: tương quan Spearman ρ giữa bốn đặc trưng (chưa biến đổi). C: median và Q1–Q3 của z-score từng đặc trưng theo nhóm (màu như A). n = 206.209 khách.*

Nhận xét: 

- Nhóm gap ngắn (mua thường xuyên) có nhiều đơn hơn (median 22 đơn so với 6 đơn ở nhóm gap dài), đa dạng sản phẩm hơn (73 so với 33) và tỉ lệ mua lại cao hơn (61,54% so với 39,37%).
- Kích thước giỏ trung bình gần như không khác giữa ba nhóm (8,64 – 9,00), và tương quan giữa mean_gap và mean_basket gần bằng 0 (−0,04). Như vậy, tần suất mua không ảnh hưởng đến số item mỗi đơn.
- Biểu đồ B: mean_basket và distinct_products tương quan thuận khá mạnh (0,68); mean_gap tương quan nghịch với distinct_products (−0,38) và reorder_rate (−0,37).
- PC1 và PC2 giải thích 78,27% phương sai. PC1 chủ yếu gắn với mean_basket và distinct_products (quy mô mua sắm), còn PC2 đối lập mean_gap (+0,567) và reorder_rate (−0,622) (mức độ gắn bó).
- Trong biểu đồ A, ba nhóm tách nhau theo hướng của mũi tên “Ngày giữa đơn” và “Mua lại”, nhưng vẫn chồng lấn đáng kể — dữ liệu không tạo thành các cụm tách biệt rõ ràng.

---

## 21. Tỉ lệ mua lại theo order_number và khoảng cách đơn trước

Tỉ lệ `reordered = 1`:

- Tất cả dòng `prior`: 58,97% (19.126.536 / 32.434.489 dòng).
- Dòng thuộc đơn `order_number ≥ 2`: 63,01% (19.126.536 / 30.356.421 dòng). Toàn bộ dòng của đơn đầu tiên có `reordered = 0`.

Tỉ lệ gộp = tổng dòng `reordered = 1` / tổng dòng trong nhóm; Q1 – Q3 là phân vị của tỉ lệ từng đơn trong nhóm.

**Theo `order_number`** (đơn `order_number ≥ 2`; trích một số mốc, đầy đủ trong `docs/customer_summary.json`)

| order_number | Số đơn  | Tỉ lệ gộp (%) | Q1 – Q3 theo đơn (%) |
| ------------ | -------:| -------------:| --------------------:|
| 2            | 206.209 | 27,24         | 5,9 – 44,4           |
| 3            | 206.209 | 38,63         | 17,4 – 60,0          |
| 4            | 182.223 | 45,83         | 25,0 – 66,7          |
| 5            | 162.633 | 50,74         | 30,4 – 75,0          |
| 10           | 101.696 | 63,66         | 46,2 – 88,9          |
| 20           | 50.731  | 73,75         | 60,0 – 100,0         |
| 30           | 29.183  | 77,81         | 66,7 – 100,0         |
| 50           | 10.910  | 81,90         | 71,4 – 100,0         |
| 75           | 3.453   | 83,79         | 75,0 – 100,0         |
| 99           | 1.374   | 84,26         | 75,0 – 100,0         |

**Theo số ngày kể từ đơn trước** (`days_since_prior_order`, đơn `order_number ≥ 2`, nhóm 30 là giá trị chặn trên)

| Số ngày | Số đơn  | Tỉ lệ gộp (%) | Q1 – Q3 theo đơn (%) |
| ------- | -------:| -------------:| --------------------:|
| 0       | 64.436  | 73,88         | 45,5 – 100,0         |
| 1       | 141.011 | 61,76         | 33,3 – 100,0         |
| 2       | 187.723 | 64,54         | 42,9 – 100,0         |
| 3       | 210.665 | 66,86         | 50,0 – 100,0         |
| 7       | 306.181 | 69,37         | 50,0 – 96,3          |
| 10      | 90.198  | 64,39         | 44,4 – 92,3          |
| 14      | 93.064  | 62,83         | 42,9 – 90,0          |
| 21      | 41.262  | 58,41         | 37,5 – 85,7          |
| 28      | 23.833  | 55,05         | 33,3 – 83,3          |
| 29      | 16.976  | 54,31         | 33,3 – 83,3          |
| 30      | 306.137 | 45,56         | 20,0 – 75,0          |

![Tỉ lệ mua lại](figures/fig_reorder_rate.png)

*Figure 23. Tỉ lệ dòng `reordered = 1` theo `order_number` (A) và theo số ngày kể từ đơn trước (B). Đường: tỉ lệ gộp; vùng tô: Q1–Q3 của tỉ lệ từng đơn; đường chấm vàng ở 30 ngày đánh dấu giá trị chặn trên. n = 30.356.421 dòng thuộc 3.008.665 đơn `order_number ≥ 2`.*

Nhận xét: 

- Biểu đồ A: tỉ lệ mua lại tăng nhanh ở những đơn đầu (27,24% ở đơn thứ 2 → 50,74% ở đơn thứ 5 → 63,66% ở đơn thứ 10), sau đó tăng chậm dần và đạt khoảng 84% từ đơn thứ 75 trở đi.
- Điều này hợp lý vì khách càng có nhiều đơn thì lịch sử càng dài, nên càng nhiều sản phẩm trong giỏ là sản phẩm đã từng mua.
- Biểu đồ B: tỉ lệ mua lại cao nhất khi hai đơn đặt trong cùng một ngày (73,88%), có một đỉnh nhỏ ở mốc 7 ngày (69,37%), sau đó giảm dần và thấp nhất ở mốc 30 ngày (45,56%). Khách quay lại càng lâu thì giỏ hàng càng ít sản phẩm cũ.
- Khoảng Q1 – Q3 theo đơn rất rộng (nhiều nhóm chạm tới 100%), cho thấy tỉ lệ mua lại giữa các đơn trong cùng một nhóm vẫn chênh lệch nhiều.

---

## 22. Cặp department cùng xuất hiện trong giỏ

Dữ liệu: 3.214.874 đơn `prior`, 21 department (210 cặp). Với department A, B: `support` = số đơn chứa cả hai / tổng số đơn; `lift` = support(A, B) / [support(A) × support(B)]. Lift của các cặp nằm trong khoảng 0,11 – 3,10; 185 / 210 cặp có lift > 1.

Tỉ lệ đơn chứa department (%): produce 74,94, dairy eggs 67,73, beverages 45,33, snacks 43,28, frozen 36,74, pantry 34,77, bakery 27,42, deli 23,96, canned goods 21,19, dry goods pasta 18,60, meat seafood 17,88, breakfast 16,34, household 14,64, personal care 9,91, international 6,89, babies 5,53, alcohol 2,63, missing 1,85, pets 1,84, other 1,09, bulk 1,05.

**10 cặp có support cao nhất**

| Cặp department         | Cùng đơn  | Support (%) | Lift |
| ---------------------- | ---------:| -----------:| ----:|
| produce + dairy eggs   | 1.769.735 | 55,05       | 1,08 |
| produce + snacks       | 1.084.254 | 33,73       | 1,04 |
| produce + beverages    | 1.072.365 | 33,36       | 0,98 |
| dairy eggs + snacks    | 1.036.951 | 32,25       | 1,10 |
| dairy eggs + beverages | 1.031.132 | 32,07       | 1,04 |
| produce + frozen       | 958.413   | 29,81       | 1,08 |
| produce + pantry       | 922.477   | 28,69       | 1,10 |
| dairy eggs + frozen    | 911.030   | 28,34       | 1,14 |
| dairy eggs + pantry    | 865.642   | 26,93       | 1,14 |
| beverages + snacks     | 736.539   | 22,91       | 1,17 |

**10 cặp có lift cao nhất**

| Cặp department                  | Cùng đơn | Support (%) | Lift |
| ------------------------------- | --------:| -----------:| ----:|
| alcohol + other                 | 2.863    | 0,09        | 3,10 |
| alcohol + pets                  | 3.941    | 0,12        | 2,52 |
| household + pets                | 21.809   | 0,68        | 2,51 |
| household + personal care       | 105.577  | 3,28        | 2,26 |
| personal care + pets            | 13.129   | 0,41        | 2,24 |
| personal care + other           | 7.323    | 0,23        | 2,11 |
| canned goods + international    | 90.221   | 2,81        | 1,92 |
| missing + other                 | 1.230    | 0,04        | 1,90 |
| canned goods + dry goods pasta  | 233.646  | 7,27        | 1,84 |
| dry goods pasta + international | 73.878   | 2,30        | 1,79 |

![Cặp department cùng giỏ](figures/fig_department_pairs.png)

*Figure 24. A: support (% đơn `prior` chứa cả hai department). B: lift (thang chia đôi tại 1; đỏ cam < 1, xanh dương > 1). Department xếp theo tỉ lệ đơn chứa department giảm dần; đường chéo để trống. n = 3.214.874 đơn.*

Nhận xét: 

- Produce + dairy eggs là cặp phổ biến nhất, xuất hiện cùng nhau trong hơn một nửa (55,05%) số đơn.
- Tuy nhiên, lift của các cặp có support cao chỉ dao động quanh 1 (0,98 – 1,17), tức là chúng cùng xuất hiện chủ yếu vì mỗi department đều phổ biến; produce + beverages thậm chí có lift < 1 (0,98).
- Các cặp có lift cao nhất lại là các department nhỏ, ít liên quan đến thực phẩm tươi: alcohol + other (3,10), household + pets (2,51), household + personal care (2,26). Trong đó household + personal care có support đáng kể (3,28%) — khách thường mua đồ gia dụng và đồ cá nhân cùng nhau.
- Canned goods, dry goods pasta và international tạo thành một nhóm có lift cao với nhau (1,79 – 1,92), có thể là nhóm nguyên liệu nấu ăn khô.
- 185/210 cặp có lift > 1; phần lớn các department có xu hướng xuất hiện cùng nhau, một phần do giỏ hàng lớn thường chứa nhiều department hơn.

---

## 23. Support và lift của cặp sản phẩm

Dữ liệu: 3.214.874 đơn `prior`, 300 sản phẩm phổ biến nhất (44.850 cặp, định nghĩa như mục 15). Scatter dùng 4.677 cặp có support ≥ 0,05%.

- Spearman ρ giữa support và lift: 0,5607 trên toàn bộ 44.850 cặp; 0,0286 (p = 0,050) trên 4.677 cặp support ≥ 0,05%. Không hiệu chỉnh multiple testing (một phép kiểm định cho mỗi tập).
- 36.028 / 44.850 cặp có lift > 1.
- 15 cặp có số đơn chứa cả hai cao nhất: lift 1,44 – 3,00.
- 50 cặp có số đơn chứa cả hai cao nhất: lift 0,99 – 5,70; 49 / 50 cặp có lift > 1.

![Support và lift của cặp sản phẩm](figures/fig_support_vs_lift.png)

*Figure 25. A: support (% đơn, thang log) và lift (thang log) của 4.677 cặp có support ≥ 0,05%; chấm cam là 15 cặp có số đơn chứa cả hai cao nhất; đường nét đứt: lift = 1. B: lift của 50 cặp có số đơn chứa cả hai cao nhất theo hạng; đường nét đứt: lift = 1. Dữ liệu: 3.214.874 đơn `prior`, 300 sản phẩm phổ biến nhất.*

Nhận xét: 

- Trên toàn bộ 44.850 cặp, support và lift có tương quan thuận (ρ = 0,5607). Nhưng khi chỉ xét 4.677 cặp có support ≥ 0,05%, tương quan gần như bằng 0 (ρ = 0,0286). Nghĩa là trong các cặp phổ biến, support cao không đồng nghĩa với lift cao.
- Biểu đồ A: 15 cặp có số đơn cao nhất (chấm cam) nằm ở phía support cao nhưng lift chỉ 1,44 – 3,00, trong khi nhiều cặp support thấp hơn lại có lift cao hơn hẳn.
- Biểu đồ B: 49/50 cặp phổ biến nhất có lift > 1 và lift dao động 0,99 – 5,70; xếp hạng theo support và theo lift cho ra hai danh sách khác nhau (khớp với mục 15).
- Khoảng 80,33% số cặp (36.028/44.850) có lift > 1. Vì vậy, khi xây dựng luật kết hợp cần đặt ngưỡng cho cả support và lift (hoặc confidence), không nên chỉ dựa vào một chỉ số.

---

## 24. Trực quan hồ sơ khách hàng bằng PCA, t-SNE và UMAP

Ba phép chiếu dùng cùng mẫu **5.000 khách** từ tập huấn luyện. PC1 và PC2 giải thích lần lượt **47,32%** và **31,17%** phương sai, tổng **78,49%**. Trong mẫu có **207 khách** có khoảng cách trung bình giữa hai đơn bằng **30 ngày** và **77 khách** có tỷ lệ mua lại bằng **0%**. [Báo cáo trực quan và Hình 26](customer-embeddings-report.md#kết-quả-trực-quan)

Histogram và boxplot dùng cùng mẫu ở đơn vị gốc. Trung vị và Q1–Q3 lần lượt là **14,56 ngày** (9,36–20,40), **9,00 sản phẩm/đơn** (5,70–13,13), **47 sản phẩm khác nhau** (25–85) và **50,00% mua lại** (32,87–64,88%). Số khách ngoài râu hộp theo quy tắc 1,5 IQR lần lượt là **0**, **137**, **272** và **0**. [Hình 27 và bảng phân phối](customer-embeddings-report.md#phân-phối-bốn-đặc-trưng)

### Thời gian chạy một cấu hình K-means

Một lượt đo trên Intel Core i5-9400F với scikit-learn 1.9.1 và 4 luồng OpenMP. K-means dùng `k=4`, `k-means++`, `n_init=10`, thuật toán Lloyd và seed 42. Mô hình fit trên 144.346 khách với bốn đặc trưng ở mục 21. Lượt đo áp dụng `log1p` cho `mean_gap`, `mean_basket` và `distinct_products` trước khi chuẩn hóa cả bốn đặc trưng theo tập huấn luyện. Bước chọn cấu hình gán nhãn cho 30.931 khách và tính Silhouette trên mẫu 5.000 khách.

- Đọc CSV và tổng hợp hồ sơ của 206.209 khách từ lịch sử `prior` mất **40,038 giây**.
- Chia tập và tiền xử lý mất **0,200 giây**.
- Fit K-means mất **0,970 giây**.
- Gán nhãn và tính Silhouette mất **0,338 giây**.
- Tổng thời gian từ lúc bắt đầu đọc CSV đến khi tính xong Silhouette là **41,547 giây**.

### Bảng đặc trưng chuẩn hóa cho K-means

Bảng có **206.209 dòng**, mỗi dòng gồm `user_id`, `split` và bốn đặc trưng đã chuẩn hóa. Ba tập `train`, `validation` và `test` lần lượt có **144.346**, **30.931** và **30.932** khách. Bảng dùng lịch sử đơn `prior` và seed chia `user_id` là 42. Áp dụng `log1p` cho `mean_basket` và `distinct_products`. Đưa `mean_gap` tính theo ngày và `reorder_rate` dạng tỷ lệ trực tiếp vào bước chuẩn hóa. Fit `StandardScaler` cho cả bốn cột trên `train` rồi áp dụng cho cả ba tập. [Bảng đặc trưng chuẩn hóa](../artifacts/customer_clustering_features_scaled.csv)

### Khảo sát số cụm K-means

Fit từng cấu hình trên **144.346 khách** thuộc `train`, sử dụng bốn cột trong bảng đặc trưng chuẩn hóa. K-means dùng `k-means++`, thuật toán Lloyd, `n_init=10` và seed 42. Tính Silhouette với khoảng cách Euclid trên cùng mẫu **5.000 khách** lấy không hoàn lại từ `validation` với seed 42. Số khách và tỷ trọng cụm tính trên toàn bộ **30.931 khách** thuộc `validation`. [Kết quả đầy đủ](../artifacts/kmeans_search.json) · [Script chạy](../src/run_kmeans_search.py)

| `k` | Silhouette | Số khách ở cụm nhỏ nhất–lớn nhất | Tỷ trọng ở cụm nhỏ nhất–lớn nhất |
|---:|---:|---:|---:|
| 2 | 0,2842 | 13.688–17.243 | 44,25%–55,75% |
| 3 | 0,2706 | 6.611–13.209 | 21,37%–42,70% |
| 4 | 0,2394 | 4.986–11.262 | 16,12%–36,41% |
| 5 | 0,2393 | 4.359–8.706 | 14,09%–28,15% |
| 6 | 0,2319 | 2.935–7.189 | 9,49%–23,24% |
| 7 | 0,2172 | 2.418–6.025 | 7,82%–19,48% |
| 8 | 0,2183 | 2.157–5.690 | 6,97%–18,40% |

Với `k=2`, Silhouette theo từng khách trên cùng mẫu 5.000 khách có trung vị **0,2998**, Q1–Q3 là **0,1707–0,4089**. Có **279 khách (5,58%)** đạt Silhouette dưới 0. [Lệnh và cấu hình kiểm tra](execution-log.md#2026-11-24-2145-gmt0700--kiểm-tra-silhouette-theo-khách-cho-k-means-k2)

### Silhouette, PCA và hồ sơ cụm cho K-means `k=2` và `k=3`

Cả hai hình dùng cùng mẫu **5.000 khách** từ `validation` trong lượt khảo sát số cụm. K-means và PCA được fit trên **144.346 khách** thuộc `train`. [Dữ liệu vẽ](../artifacts/kmeans_plot_data.csv) · [Cấu hình và số liệu](kmeans_diagnostics_summary.json)

![Phân phối Silhouette theo cụm cho K-means k bằng 2 và 3](figures/fig_kmeans_silhouette.png)

*Hình 28. A và B lần lượt là `k=2` và `k=3`. Mỗi dải chứa giá trị Silhouette Euclid đã sắp xếp của khách trong một cụm. Chiều cao dải tỷ lệ với số khách trong mẫu. Đường đứt nét là trung bình Silhouette của từng cấu hình.* [PDF vector](figures/fig_kmeans_silhouette.pdf)

Silhouette trung bình là **0,2842** với `k=2` và **0,2706** với `k=3`. Số khách có Silhouette dưới 0 lần lượt là **279 (5,58%)** và **205 (4,10%)** trong mẫu của mỗi cấu hình.

![Cùng một phép chiếu PCA tô màu theo cụm K-means k bằng 2 và 3](figures/fig_kmeans_pca.png)

*Hình 29. A và B tô màu và đổi ký hiệu theo nhãn K-means tương ứng với `k=2` và `k=3`. Hai panel dùng cùng tọa độ PCA, thang trục và mẫu khách. Mã cụm được gán riêng cho mỗi cấu hình. PC1 và PC2 giải thích lần lượt **48,57%** và **30,06%** phương sai trên tập `train`.* [PDF vector](figures/fig_kmeans_pca.pdf)

Hồ sơ cụm dùng toàn bộ **30.931 khách `validation`** cho mỗi `k`. Tỷ trọng được tính trong từng cấu hình. Mỗi chỉ số hành vi là **trung vị [Q1–Q3]** của lịch sử `prior`, ở đơn vị gốc. [Tải bảng CSV](../artifacts/kmeans_cluster_profiles.csv)

| `k` | Cụm | Số khách | Tỷ trọng (%) | Khoảng cách giữa đơn (ngày) | Giỏ trung bình (sản phẩm/đơn) | Sản phẩm khác nhau (sản phẩm) | Tỷ lệ mua lại (%) | Số đơn `prior` |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 13.688 | 44,25 | 19,25 [14,33–24,25] | 5,89 [3,74–8,50] | 24 [14–36] | 37,04 [22,19–54,76] | 6 [4–9] |
| 2 | 1 | 17.243 | 55,75 | 11,29 [7,72–15,73] | 11,67 [8,64–15,83] | 80 [54–120] | 57,59 [44,00–70,00] | 16 [9–29] |
| 3 | 0 | 11.111 | 35,92 | 20,00 [16,20–24,19] | 9,50 [7,12–12,67] | 41 [28–58] | 30,77 [20,00–41,58] | 5 [4–8] |
| 3 | 1 | 6.611 | 21,37 | 16,00 [10,82–21,50] | 3,67 [2,50–5,00] | 14 [9–22] | 55,56 [40,00–71,11] | 7 [4–13] |
| 3 | 2 | 13.209 | 42,70 | 10,00 [7,14–13,50] | 11,34 [8,44–15,50] | 90 [59–133] | 61,97 [51,32–72,26] | 20 [12–34] |

---

### Khảo sát GMM và so sánh với K-means

#### Dữ liệu và cấu hình thực chạy

Khảo sát **28 cấu hình GMM**: `k=2–8` × `full`, `tied`, `diag`, `spherical`. Fit trên **144.346 khách train**, từ lịch sử `prior`. Bốn đặc trưng và bước tiền xử lý giữ nguyên như bảng chuẩn hóa ở trên. Chỉ `mean_basket` và `distinct_products` qua `log1p`; `StandardScaler` được fit trên train. **30.931 khách validation** dùng cho số khách từng cụm, hồ sơ và log-likelihood. **30.932 khách test chưa được dùng để đánh giá hoặc chọn mô hình**.

GMM dùng EM, `init_params="kmeans"`, `n_init=5`, `max_iter=300`, `tol=0.001`, `reg_covar=1e-6`, seed **42**. `full`: mỗi thành phần có ma trận hiệp phương sai đầy đủ; `tied`: dùng chung một ma trận đầy đủ; `diag`: mỗi thành phần có ma trận chéo; `spherical`: mỗi thành phần có một phương sai chung cho các chiều. [Tài liệu GaussianMixture](https://scikit-learn.org/stable/modules/generated/sklearn.mixture.GaussianMixture.html).

Chạy lại 7 cấu hình K-means với `k-means++`, Lloyd, `n_init=10`, seed 42; Silhouette và số khách từng cụm khớp kết quả trước. Silhouette, Davies–Bouldin (DB) và Calinski–Harabasz (CH) đều được tính trên **cùng 5.000 khách validation**, lấy không hoàn lại bằng `RandomState(42).permutation`, trong không gian **4 đặc trưng đã chuẩn hóa**, không phải tọa độ PCA. GMM được gán nhãn bằng thành phần có posterior lớn nhất.

Silhouette và CH: giá trị cao hơn; DB: giá trị thấp hơn. BIC/AIC chỉ tính cho GMM trên **toàn bộ train**; giá trị thấp hơn. Log-likelihood là trung bình log mật độ tự nhiên trên **toàn bộ validation**; giá trị cao hơn. [Chỉ số phân cụm](https://scikit-learn.org/stable/modules/clustering.html#clustering-performance-evaluation) · [BIC và GMM](https://scikit-learn.org/stable/modules/mixture.html#selecting-the-number-of-components-in-a-classical-gaussian-mixture-model).

**28/28 cấu hình GMM hội tụ**. Bảng ghi số vòng EM của lần khởi tạo được giữ lại. Đây là một seed thí nghiệm với nhiều lần khởi tạo nội bộ; chưa có phân phối chỉ số qua nhiều seed hoặc khoảng tin cậy.

#### Các cấu hình theo hai tiêu chí đã ghi

| Cách lấy cấu hình | Mô hình | Silhouette ↑ | DB ↓ | CH ↑ | Silhouette âm (%) | Cụm nhỏ nhất (%) |
|---|---|---:|---:|---:|---:|---:|
| K-means: Silhouette cao nhất | K-means k=2 | 0,2842 | 1,3874 | 2.259,9 | 5,58 | 44,25 |
| GMM: Silhouette cao nhất | GMM tied k=2 | 0,2961 | 1,3718 | 2.227,9 | 1,80 | 37,32 |
| GMM: BIC thấp nhất | GMM full k=8 | 0,0774 | 1,9130 | 760,2 | 35,42 | 4,76 |

Trong lưới đã chạy, GMM tied k=2 có Silhouette cao nhất của GMM, chênh **0,0118** so với K-means k=2. BIC thấp nhất thuộc GMM full k=8 với **1.331.740,1**; Silhouette của cấu hình đó là **0,0774**. Giá trị k tại BIC nhỏ nhất là biên trên của lưới khảo sát (8); chưa chạy k>8.

#### Toàn bộ chỉ số phân hoạch trên cùng mẫu validation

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

![Chỉ số phân hoạch và thời gian fit của GMM và K-means](figures/fig_gmm_partition_search.png)

*Hình 30. A: Silhouette; B: Davies–Bouldin; C: Calinski–Harabasz; D: thời gian fit (giây, trục log). A–C dùng cùng 5.000 khách validation. Đường xanh là K-means; bốn kiểu nét/marker màu cam là bốn dạng hiệp phương sai GMM. Mỗi điểm là một lượt fit với số lần khởi tạo đã nêu, không có thanh sai số.* [PDF vector](figures/fig_gmm_partition_search.pdf)

Thời gian fit được đo trong cùng phiên trên Intel Core i5-9400F, `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1`, `MKL_NUM_THREADS=1`; không gồm đọc dữ liệu, predict hoặc tính chỉ số. GMM dùng 5 lần khởi tạo, K-means dùng 10; đây là thời gian của các cấu hình thực chạy, chưa phải phép đo với ngân sách tối ưu hóa bằng nhau.

#### BIC, AIC, log-likelihood và hội tụ của 28 cấu hình GMM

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

![Tiêu chí mật độ và entropy của GMM](figures/fig_gmm_density_search.png)

*Hình 31. A: BIC train; B: AIC train; C: log-likelihood trung bình trên validation; D: trung vị entropy posterior đã chia cho log(k) trên validation. Kiểu nét và marker phân biệt bốn dạng hiệp phương sai, như Hình 30. Mỗi điểm dùng 144.346 khách train và 30.931 khách validation theo phạm vi chỉ số tương ứng.* [PDF vector](figures/fig_gmm_density_search.pdf)

#### Silhouette theo cụm và cùng phép chiếu PCA

![Silhouette và PCA của K-means và GMM](figures/fig_gmm_selected_diagnostics.png)

*Hình 32. A/C: K-means k=2; B/D: GMM tied k=2, lấy theo Silhouette cao nhất trong từng thuật toán. A–B: Silhouette theo khách được sắp xếp trong từng cụm; đường đứt nét là trung bình. C–D: cùng 5.000 khách, cùng tọa độ và giới hạn trục PCA; PCA fit trên train, PC1/PC2 giải thích 48,57%/30,06% phương sai. Mã và màu cụm được định nghĩa riêng cho từng mô hình; cùng mã không khẳng định hai cụm tương ứng.* [PDF vector](figures/fig_gmm_selected_diagnostics.pdf)

| Phân hoạch | Silhouette trung vị [Q1–Q3] | Khách có Silhouette âm / 5.000 | ARI với K-means trên 30.931 khách |
|---|---:|---:|---:|
| K-means k=2 | 0,2998 [0,1707–0,4089] | 279 | 1,0000 |
| GMM tied k=2 | 0,3124 [0,1808–0,4198] | 90 | 0,7415 |
| GMM full k=8 | 0,1002 [-0,0772–0,2488] | 1771 | 0,1354 |

ARI ở bảng trên đo mức khớp giữa hai thuật toán trên cùng khách; chưa phải phép đo độ ổn định qua các lần lấy mẫu hoặc seed.

#### Xác suất gán thành phần và entropy posterior

Posterior lớn nhất là `max_j p(j|x)`. Entropy chuẩn hóa là `−Σ p(j|x) log p(j|x) / log(k)`, với `0 log 0 = 0`; giá trị 0 ứng với toàn bộ posterior ở một thành phần và 1 ứng với posterior đều trên k thành phần. Đây là xác suất theo mô hình GMM, chưa được kiểm chuẩn bằng nhãn phân khúc thực.

| Cấu hình GMM | Max posterior trung vị [Q1–Q3] | Entropy chuẩn hóa trung vị [Q1–Q3] |
|---|---:|---:|
| GMM tied k=2 | 0,8648 [0,7067–0,9572] | 0,5715 [0,2550–0,8729] |
| GMM full k=8 | 0,7223 [0,5714–0,8631] | 0,3549 [0,2318–0,4694] |

![Phân phối posterior và entropy của hai cấu hình GMM](figures/fig_gmm_posteriors.png)

*Hình 33. Hàm phân phối tích lũy thực nghiệm trên toàn bộ 30.931 khách validation: A: posterior lớn nhất; B: entropy chuẩn hóa. Đường cam liền: cấu hình GMM lấy theo Silhouette; đường xám đứt: cấu hình lấy theo BIC. Không đặt ngưỡng chắc chắn hoặc mơ hồ.* [PDF vector](figures/fig_gmm_posteriors.pdf)

#### Hồ sơ các cụm ở đơn vị gốc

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

#### Artifact và tái lập

[Kết quả đầy đủ JSON](../artifacts/gmm_comparison.json) · [Toàn bộ chỉ số CSV](../artifacts/gmm_comparison_metrics.csv) · [Hồ sơ cụm CSV](../artifacts/gmm_cluster_profiles.csv) · [Nhãn và posterior theo khách validation](../artifacts/gmm_validation_assignments.csv) · [Dữ liệu vẽ](../artifacts/gmm_comparison_plot_data.csv) · [Metadata hình](gmm_figures_summary.json).

Các mô hình thăm dò được lưu tại `artifacts/kmeans_exploratory.joblib`, `artifacts/gmm_silhouette_exploratory.joblib` và `artifacts/gmm_bic_exploratory.joblib`. Chúng nhận **4 đặc trưng đã chuẩn hóa theo đúng thứ tự**; chưa đóng gói bộ tiền xử lý cho đầu vào đơn vị gốc và chưa phải pipeline triển khai cuối.

SHA-256 của bảng đặc trưng: `ced1f576c58c39dae5141dd27f5cd4291fd77176e2774119338b109cb7a38a29`. Phiên bản: scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.0.6. Thời gian toàn script: **290,3 giây** (gồm fit, tính chỉ số, tổng hợp hồ sơ và ghi artifact; không gồm vẽ hình).

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_gmm_comparison.py
MPLCONFIGDIR=/tmp/instacart-matplotlib .venv/bin/python src/visualize_gmm_comparison.py
```

Các artifact dưới `artifacts/` đang được Git ignore theo cấu hình hiện có.

---

### Kiểm tra PCA và phân hoạch bằng ngưỡng PC1 của baseline K-means

Lượt kiểm tra dùng lại bốn feature và SHA-256 của bảng chuẩn hóa trong khảo sát K-means.
`mean_basket` và `distinct_products` qua `log1p`; cả bốn biến được chuẩn hóa bằng
`StandardScaler` fit trên **144.346 khách train**. PCA SVD toàn phần và mô hình được fit
trên train; các profile và đối chiếu nhãn dùng **30.931 khách validation**. Không đánh giá
test. Seed là **42**, K-means dùng `k-means++`, Lloyd và `n_init=10`.
[Script tái lập](../src/check_customer_engagement.py) ·
[Cấu hình và kết quả JSON](customer_engagement_summary.json).

#### PCA loading matrix và hệ số tạo PC

Loading dưới đây là tương quan Pearson giữa feature đã biến đổi/chuẩn hóa và PC score,
tính trên train. Dấu mỗi PC được đặt để hệ số có trị tuyệt đối lớn nhất mang dấu dương.
Loading được tính bằng `coefficient * sqrt(eigenvalue) / std(feature, ddof=1)`.
[Loading CSV](../artifacts/engagement_pca_loadings.csv) ·
[Phương sai CSV](../artifacts/engagement_pca_variance.csv).

| Feature | PC1 | PC2 | PC3 | PC4 |
|---|---:|---:|---:|---:|
| `mean_gap` | -0,5871 | -0,5947 | 0,5311 | 0,1398 |
| `mean_basket` | 0,7639 | -0,5487 | 0,1918 | -0,2803 |
| `distinct_products` | 0,9078 | -0,2565 | -0,0929 | 0,3187 |
| `reorder_rate` | 0,4363 | 0,6942 | 0,5723 | 0,0159 |
| Phương sai giải thích (%) | 48,5651 | 30,0615 | 16,3754 | 4,9980 |
| Phương sai tích lũy (%) | 48,5651 | 78,6266 | 95,0020 | 100,0000 |

Hệ số để tính PC khác loading tương quan. Với `z` là bốn feature đã chuẩn hóa, PC1
được tính bằng tích vô hướng của `(z - PCA.mean_)` với vector
`(-0,421226; 0,548086; 0,651298; 0,313021)` theo thứ tự feature trong bảng.
`PCA.mean_` và hệ số đầy đủ được lưu trong
[JSON](customer_engagement_summary.json) và
[coefficient CSV](../artifacts/engagement_pca_coefficients.csv).
[Định nghĩa thuộc tính PCA](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html).

#### Cluster profile ở đơn vị gốc

Bảng sau trình bày trung vị; Q1–Q3 và tỷ trọng có trong
[profile CSV](../artifacts/engagement_cluster_profiles.csv) và bảng profile K-means phía trên.
Profile mới khớp profile đã lưu trong sai số số thực `1e-12`.

| `k` | Cụm | Số khách | `mean_gap` (ngày) | `mean_basket` (sản phẩm/đơn) | `distinct_products` (sản phẩm) | `reorder_rate` (%) | Số đơn `prior` |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0 | 13.688 | 19,25 | 5,89 | 24 | 37,04 | 6 |
| 2 | 1 | 17.243 | 11,29 | 11,67 | 80 | 57,59 | 16 |
| 3 | 0 | 11.111 | 20,00 | 9,50 | 41 | 30,77 | 5 |
| 3 | 1 | 6.611 | 16,00 | 3,67 | 14 | 55,56 | 7 |
| 3 | 2 | 13.209 | 10,00 | 11,34 | 90 | 61,97 | 20 |

![Loading PCA, phương sai và profile chuẩn hóa của K-means](figures/fig_customer_engagement_diagnostics.png)

*Hình 34. A: loading tương quan trên train. B: tỷ lệ phương sai từng PC trên train.
C và D: trung vị, Q1–Q3 của bốn feature đã chuẩn hóa trên toàn bộ 30.931 khách validation,
lần lượt cho K-means `k=2` và `k=3`; mã cụm được gán riêng theo từng cấu hình.
Gap, Basket, Diversity và Reorder lần lượt là bốn feature theo thứ tự trong bảng loading.
Điểm là trung vị, thanh sai số là Q1–Q3; đường đứt là z-score 0. Số khách từng cụm
ghi trong bảng profile. Hình rộng 183 mm; không thực hiện kiểm định giữa các cụm.*
[PDF vector](figures/fig_customer_engagement_diagnostics.pdf) ·
[Dữ liệu profile chuẩn hóa](../artifacts/engagement_standardized_profiles.csv).

#### Đối chiếu với các khoảng trên PC1

Fit K-means một chiều trên PC1 train với cùng `k`, seed và `n_init`; sắp tâm tăng dần
và dùng trung điểm giữa hai tâm liên tiếp làm ngưỡng. Áp dụng ngưỡng cố định cho validation.
Độ khớp nhãn là tỷ lệ bằng nhau sau ghép mã một-một tối đa bằng thuật toán Hungarian.
ARI tính trên toàn validation. Silhouette của **cả hai cách gán nhãn** đều dùng khoảng cách
Euclid trong **cùng không gian bốn feature chuẩn hóa**, trên cùng mẫu **5.000 khách
validation** từ `RandomState(42).permutation`, không tính trên PC1 đơn lẻ.

| `k` | Ngưỡng PC1 từ train | ARI với K-means 4D | Độ khớp nhãn (%) | Số nhãn khác | Silhouette K-means 4D | Silhouette nhãn từ PC1 |
|---:|---|---:|---:|---:|---:|---:|
| 2 | -0,146985 | 0,9415 | 98,5161 | 459 | 0,284238 | 0,285797 |
| 3 | -1,037398; 0,684072 | 0,3611 | 71,0194 | 8.964 | 0,270573 | 0,193478 |

Tổng bình phương giữa cụm được tính trên train bằng
`sum_c n_c * (mean_c - mean_all)^2` cho mỗi PC, rồi chia tổng qua các PC.
Với `k=2`, tỷ trọng của PC1 và PC2 lần lượt là **99,8199%** và **0,1746%**.
Với `k=3`, hai tỷ trọng lần lượt là **66,9545%** và **32,7144%**.
Đây là tỷ trọng của tổng bình phương **giữa cụm**, khác phương sai giải thích PCA.

Tương quan Spearman trên validation: `PC1`–`n_orders` là **0,6406**;
`distinct_products`–`n_orders` là **0,6698**; `mean_basket`–`n_orders` là **0,0556**;
`mean_gap`–`mean_basket` là **-0,0334**; `mean_basket`–`reorder_rate` là **0,0759**.
[Ma trận Spearman đầy đủ](../artifacts/engagement_spearman.csv) ·
[PC score và nhãn từng khách](../artifacts/engagement_validation_assignments.csv) ·
[Silhouette từng khách trong mẫu](../artifacts/engagement_silhouette_samples.csv).

Các giá trị trên là thống kê mô tả của các tập khách cố định trong một lượt fit với seed 42.
Không thực hiện kiểm định mô hình nhân tố tiềm ẩn hoặc xác thực thang đo Customer Engagement.

### Đặc trưng phong cách mua hàng và chẩn đoán cửa sổ gần nhất

Lượt chạy chỉ tạo feature từ prior, đo đặc tính cửa sổ và phân phối; số lượt fit
K-means/GMM mới: **0**. Giữ split theo user_id, seed 42: **144.346 train**, **30.931
validation**, **30.932 test**. Thống kê chọn biểu diễn chỉ sử dụng train, không lấy mẫu.

#### Bảng đầu vào và đối soát

Đã tổng hợp **206.209 khách**, **3.214.874 đơn prior** và **32.434.489 dòng sản phẩm**.
Bảng scalar có **12 candidate**, gồm recent với W=5, cùng bốn cột context
`n_orders`, `n_items`, `n_gap_observations`, `n_recent_orders`.
Bảng profiling riêng có **24 tỷ lệ giờ và 7 tỷ lệ mã ngày**, không thuộc input clustering.
Các feature scalar hữu hạn; tổng hai vector tỷ lệ bằng 1 trong sai số tuyệt đối 1e-12.
Không impute feature hoặc loại khách. Gap thiếu ở đơn đầu được loại khỏi thống kê gap
theo cấu trúc dữ liệu. Giá trị gap 0 được giữ; gap 30 là giá trị đã chạm trần mã hóa.

Bốn feature gốc được tính lại và đưa qua đúng log/scaler baseline, fit scaler trên train.
Sai khác tuyệt đối lớn nhất so với bảng chuẩn hóa cũ: **0**, gồm kiểm tra lại sau khi
đọc CSV bằng float_precision="round_trip" (đối soát toàn bộ IDs/split). Mean gap được
tính theo float32 như baseline rồi mở rộng sang float64 trước khi ghi, giữ nguyên giá trị.
IQR dùng quantile nội suy tuyến tính. `basket_size_trend` là hệ số OLS của số sản phẩm
trên order_number, đơn vị sản phẩm/bước đơn; dùng thống kê tổng số nguyên trước phép chia.
`basket_jaccard_mean` lấy trung bình không trọng số của intersection/union giữa các cặp
giỏ liền nhau. Tỷ lệ ban ngày là số đơn giờ 9–16 chia số đơn prior; hai concentration
là tỷ lệ ở giờ/mã ngày có nhiều đơn nhất.

#### Cửa sổ W=3,5,10 trên train

Mỗi cửa sổ dùng tối đa W đơn prior cuối có order_number ≥ 2. Tỷ lệ recent là tổng dòng
mua lại chia tổng dòng sản phẩm trong cửa sổ; khách ít đơn dùng số đơn hiện có.
`span` là tổng **m−1 gap nội bộ được ghi nhận**, không cộng gap dẫn vào đơn đầu cửa sổ.
Delete-one là trung bình độ thay đổi tuyệt đối của tỷ lệ gộp khi lần lượt bỏ một đơn,
trừ cả tử số và mẫu số. Đây là thống kê độ nhạy theo đơn, không phải CI.

Toàn train có **144.346 khách**; cohort cố định có ít nhất 10 đơn hợp lệ gồm **65.614
khách**. Cohort này chỉ dùng chẩn đoán, không thay tập khách chính. Các ô có dạng
trung vị [Q1–Q3]; chênh lệch tỷ lệ và delete-one trình bày bằng **điểm phần trăm (đpt)**.

| Cohort | W | Đủ W (%) | Số đơn thực dùng | Dòng SP cửa sổ | Span (ngày ghi nhận) | Median abs(recent−global), đpt | Median delete-one, đpt | Có gap 30 (%) |
|---|---:|---:|---|---|---|---:|---:|---:|
| Toàn train | 3 | 88,39 | 3,00 [3,00–3,00] | 26,00 [15,00–39,00] | 29,00 [15,00–41,00] | 6,77 | 6,17 | 36,51 |
| Toàn train | 5 | 70,94 | 5,00 [4,00–5,00] | 39,00 [22,00–61,00] | 46,00 [28,00–71,00] | 3,33 | 3,94 | 46,10 |
| Toàn train | 10 | 45,46 | 8,00 [4,00–10,00] | 58,00 [29,00–101,00] | 75,00 [41,00–119,00] | 0,00 | 2,46 | 54,59 |
| ≥10 đơn hợp lệ | 3 | 100,00 | 3,00 [3,00–3,00] | 28,00 [18,00–43,00] | 21,00 [13,00–35,00] | 11,27 | 5,35 | 21,05 |
| ≥10 đơn hợp lệ | 5 | 100,00 | 5,00 [5,00–5,00] | 47,00 [30,00–70,00] | 43,00 [28,00–66,00] | 9,46 | 3,20 | 31,21 |
| ≥10 đơn hợp lệ | 10 | 100,00 | 10,00 [10,00–10,00] | 94,00 [61,00–136,00] | 99,00 [65,00–139,00] | 5,85 | 1,69 | 45,85 |

Mọi cửa sổ có 144.346 giá trị delete-one hợp lệ trên toàn train và 65.614 trong cohort
≥10; số đơn thực dùng nhỏ nhất trên toàn train là 2. Equality số thực dùng atol=1e-12,
rtol=0. Equality cấu trúc áp dụng khi số đơn hợp lệ ≤ W, khi đó cửa sổ chứa toàn bộ
lịch sử đủ điều kiện của khách. Bảng từng khách/W lưu cả split, số gap nội bộ bằng 30
(`n_capped_gaps`) và cờ có ít nhất một gap như vậy.

| Cohort | W | Spearman recent–global | Equality cấu trúc (%) | Equality quan sát (%) |
|---|---:|---:|---:|---:|
| Toàn train | 3 | 0,8791 | 21,15 | 21,83 |
| Toàn train | 5 | 0,9339 | 35,81 | 36,11 |
| Toàn train | 10 | 0,9745 | 57,85 | 57,94 |
| ≥10 đơn hợp lệ | 3 | 0,7163 | 0,00 | 0,26 |
| ≥10 đơn hợp lệ | 5 | 0,8035 | 0,00 | 0,28 |
| ≥10 đơn hợp lệ | 10 | 0,9080 | 7,28 | 7,46 |

| Cohort | Hai W | Spearman giữa hai recent rate | Median chênh lệch tuyệt đối (đpt) |
|---|---|---:|---:|
| Toàn train | 3–5 | 0,9444 | 3,45 |
| Toàn train | 3–10 | 0,8971 | 5,15 |
| Toàn train | 5–10 | 0,9574 | 2,03 |
| ≥10 đơn hợp lệ | 3–5 | 0,9036 | 4,56 |
| ≥10 đơn hợp lệ | 3–10 | 0,7835 | 7,41 |
| ≥10 đơn hợp lệ | 5–10 | 0,8839 | 5,03 |

![Chẩn đoán đo lường cửa sổ recent](figures/fig_recent_window_measurement.png)

*Hình 35. A: tỷ lệ đủ W đơn trên 144.346 khách train. B–D: ECDF trên cùng 65.614
khách train có ít nhất 10 đơn hợp lệ; lần lượt là span từ gap đã ghi nhận, chênh lệch
tuyệt đối recent–global và độ nhạy delete-one. Màu xanh dương/cam/xanh lá tương ứng
W=3/5/10. Đơn vị trên trục phần trăm là mức thay đổi tuyệt đối của tỷ lệ. Hình rộng
183 mm. Không thực hiện kiểm định suy luận.* [PDF vector](figures/fig_recent_window_measurement.pdf).

#### Phân phối 11 candidate ngoài recent; hình mới cho 7 candidate

11 biến gồm `mean_gap`, `gap_iqr`, `mean_basket`, `basket_iqr`, `basket_size_trend`,
`distinct_products`, `reorder_rate`, `basket_jaccard_mean`, `daytime_order_share`,
`hour_concentration`, `weekday_concentration`. Bốn biến baseline đã có Hình 27;
lượt này chỉ bổ sung hình phân phối cho bảy biến mới. Mỗi hàng dưới dùng **144.346
khách train**, đơn vị gốc; bốn tỷ lệ cuối có miền [0,1].

| Feature | Min–max | Trung vị [Q1–Q3] | P01–P99 | Skewness | Excess kurtosis |
|---|---|---|---|---:|---:|
| `gap_iqr` | 0,00–30,00 | 7,50 [4,00–12,50] | 0,00–24,00 | 0,662 | -0,220 |
| `basket_iqr` | 0,00–48,25 | 4,00 [2,50–6,75] | 0,00–17,00 | 1,677 | 5,443 |
| `basket_size_trend` | -33,50–36,00 | 0,01 [-0,29–0,36] | -5,00–5,00 | 0,183 | 24,453 |
| `basket_jaccard_mean` | 0,00–1,00 | 0,15 [0,09–0,24] | 0,00–0,67 | 1,813 | 5,396 |
| `daytime_order_share` | 0,00–1,00 | 0,67 [0,50–0,82] | 0,00–1,00 | -0,440 | -0,227 |
| `hour_concentration` | 0,07–1,00 | 0,26 [0,20–0,33] | 0,12–0,67 | 1,458 | 2,799 |
| `weekday_concentration` | 0,14–1,00 | 0,35 [0,29–0,50] | 0,19–1,00 | 1,194 | 1,403 |

| Feature | Bằng 0 (%) | Bằng 1 (%) | Ngoài fence Tukey (%) |
|---|---:|---:|---:|
| `gap_iqr` | 5,88 | 2,18 | 0,53 |
| `basket_iqr` | 1,39 | 5,80 | 3,04 |
| `basket_size_trend` | 2,44 | 1,24 | 18,16 |
| `basket_jaccard_mean` | 3,18 | 0,20 | 4,23 |
| `daytime_order_share` | 1,84 | 12,10 | 1,85 |
| `hour_concentration` | 0,00 | 0,22 | 5,53 |
| `weekday_concentration` | 0,00 | 1,13 | 1,81 |

`basket_size_trend`: âm **46,26%**, bằng 0 **2,44%**, dương **51,30%**.
Fence Tukey là [Q1−1,5×IQR; Q3+1,5×IQR], dùng bất đẳng thức nghiêm ngặt
bên ngoài fence. Đây là thống kê mô tả; không loại, cắt hoặc winsorize giá trị.
Excess kurtosis dùng ước lượng Fisher hiệu chỉnh của pandas; phân phối chuẩn có giá trị 0.

#### Đối chiếu phép biến đổi, chưa áp dụng vào baseline

`log1p(x)=ln(1+x)`; `signed_log1p(x)=sign(x)×ln(1+abs(x))`.
Các giá trị sau chỉ là chẩn đoán phân phối trên train. Chưa fit scaler mới,
chưa cập nhật input/model baseline và chưa chọn phép biến đổi cuối.

| Feature | Phép biến đổi khảo sát | Skew trước | Skew sau | Excess kurtosis trước | Excess kurtosis sau |
|---|---|---:|---:|---:|---:|
| `gap_iqr` | `log1p` | 0,662 | -0,849 | -0,220 | 0,243 |
| `basket_iqr` | `log1p` | 1,677 | -0,207 | 5,443 | -0,076 |
| `basket_size_trend` | `signed_log1p` | 0,183 | 0,008 | 24,453 | 1,876 |

![Phân phối độ dao động và xu hướng](figures/fig_style_dispersion_distributions.png)

*Hình 36. A–C: histogram 50 bin bằng nhau trong toàn miền từng biến gốc.
D–F: histogram 50 bin sau log1p cho gap_iqr/basket_iqr và signed-log1p cho trend.
G–I: ECDF toàn miền biến gốc. Mỗi panel dùng 144.346 khách train, không cắt đuôi.
Gap đo bằng ngày được ghi nhận, basket IQR bằng sản phẩm/đơn, trend bằng sản phẩm/bước đơn.
Đường chấm ở C/F là 0. Hình rộng 183 mm.*
[PDF vector](figures/fig_style_dispersion_distributions.pdf).

![Phân phối bốn biến tỷ lệ mới](figures/fig_style_bounded_distributions.png)

*Hình 37. A–D: histogram 30 bin bằng nhau trong [0,1]; E–H: ECDF của cùng biến.
Mỗi panel dùng 144.346 khách train; các giá trị biên 0/1 được giữ. Hình rộng 183 mm.*
[PDF vector](figures/fig_style_bounded_distributions.pdf).

#### Quan hệ giữa feature và độ dài lịch sử

Spearman được tính trên toàn train ở đơn vị gốc, không lấy mẫu hoặc kiểm định p-value.

| Hai biến | Spearman |
|---|---:|
| `mean_gap` – `gap_iqr` | 0,2466 |
| `mean_basket` – `basket_iqr` | 0,6688 |
| `mean_basket` – `basket_size_trend` | 0,0448 |
| `reorder_rate` – `basket_jaccard_mean` | 0,6805 |
| `n_orders` – `gap_iqr` | 0,0826 |
| `n_orders` – `basket_iqr` | 0,2985 |
| `n_orders` – `hour_concentration` | -0,6153 |
| `n_orders` – `weekday_concentration` | -0,4552 |

![Quan hệ feature và số đơn](figures/fig_style_feature_dependence.png)

*Hình 38. Hexbin của tám cặp biến trong bảng, dùng toàn bộ 144.346 khách train.
Mỗi lưới có gridsize=30; chỉ hiển thị ô có ít nhất một khách, chung thang màu logarithmic
theo số khách/ô. Dữ liệu ở đơn vị gốc, không cắt đuôi. Spearman ghi ở từng panel.
Hình rộng 183 mm. Không thực hiện kiểm định suy luận.*
[PDF vector](figures/fig_style_feature_dependence.pdf).

#### Artifact và lệnh tái lập

[12 candidate và context](../artifacts/customer_style_features.csv) ·
[31 tỷ lệ profiling](../artifacts/customer_style_profiles.csv) ·
[Cache từng đơn](../artifacts/customer_prior_order_features.csv) ·
[Schema và vai trò](../artifacts/customer_style_features_schema.json) ·
[Manifest cache](../artifacts/customer_style_features_manifest.json).

[Cửa sổ từng khách/W](../artifacts/customer_recent_windows.csv) ·
[Thống kê cửa sổ hai cohort](../artifacts/recent_window_measurement_summary.csv) ·
[Đối chiếu hai W](../artifacts/recent_window_pairwise_comparisons.csv) ·
[Phân phối đầy đủ 11 biến](../artifacts/customer_style_distribution_stats.csv) ·
[Thống kê phép biến đổi](../artifacts/customer_style_transform_diagnostics.csv) ·
[Spearman 11 biến và context](../artifacts/customer_style_spearman.csv) ·
[IDs train](../artifacts/customer_style_diagnostic_train_ids.csv) ·
[Manifest chẩn đoán và hash hình/bảng](../artifacts/customer_style_measurement_manifest.json).

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/export_customer_style_features.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/instacart-matplotlib .venv/bin/python src/analyze_customer_style_measurements.py
```

Cache được xác thực hash trước khi tái dùng; đổi nguồn/code/config hoặc sửa output
làm cache bị từ chối và cần rebuild tường minh. Các CSV và manifest dưới artifacts/
được Git ignore theo cấu hình hiện có.

Thời gian full build cuối: **63,70 giây**; chẩn đoán và vẽ: **18,02 giây**.

<!-- style-clustering-results:start -->
## 25. So sánh phong cách mua hàng: 37 lượt fit và hai ablation

Đã chạy 37 lượt fit ngoài: 21 cấu hình seed42, 4 lượt lặp A0 seed43/44 và 12 lượt ablation. Tất cả 37 lượt hoàn thành và hội tụ. n_init=10 cho K-means và n_init=5 cho GMM là khởi tạo bên trong lượt fit.

Fit toàn bộ 144.346 khách train; gán nhãn/profile trên 30.931 khách validation. Cùng 5.000 user_id validation từ RandomState42 permutation cho các điểm phân hoạch. 30.932 khách test chỉ được chuẩn bị ma trận, không đánh giá hoặc chọn mô hình.

Tiền xử lý được chạy và lưu trước khi fit: log1p cho mean_basket, distinct_products, basket_iqr; signed-log1p cho basket_size_trend; StandardScaler fit train cho 12 scalar. W=5. Hai vector 31 tỷ lệ giờ/ngày chỉ profiling. Các lượt fit chỉ đọc NPY đã chuẩn hóa. A0 đủ12 biến; A1 bỏ distinct_products; A2 bỏ hour_concentration/weekday_concentration, giữ daytime_order_share. A1/A2 độc lập, không loại tích lũy.

GMM dùng init_params=kmeans, max_iter=300, tol=1e-3, reg_covar=1e-6. K-means dùng k-means++, Lloyd. Chọn cấu hình đại diện theo Silhouette full12 validation seed42 lớn nhất trong các cấu hình hội tụ; hòa chính xác ưu tiên k nhỏ rồi tied. Giữ k/covariance đó khi lặp seed và ablation.

| Thuật toán | k | Silhouette full12 | Davies–Bouldin | Train BIC | Fit (s) |
|---|---:|---:|---:|---:|---:|
| K-means | 2 | 0.171605 | 2.108959 | not applicable | 0.49 |
| K-means | 3 | 0.174151 | 1.805441 | not applicable | 0.46 |
| K-means | 4 | 0.133542 | 1.993162 | not applicable | 0.65 |
| K-means | 5 | 0.136592 | 1.984832 | not applicable | 0.70 |
| K-means | 6 | 0.140765 | 1.877605 | not applicable | 1.20 |
| K-means | 7 | 0.126868 | 1.908218 | not applicable | 1.16 |
| K-means | 8 | 0.115052 | 1.914634 | not applicable | 1.18 |
| GMM tied | 2 | 0.149224 | 2.565882 | 3998432.8 | 7.34 |
| GMM tied | 3 | 0.154551 | 2.109687 | 3940898.5 | 7.72 |
| GMM tied | 4 | 0.156338 | 2.026066 | 3890215.6 | 9.00 |
| GMM tied | 5 | 0.120651 | 2.066256 | 3860405.6 | 8.23 |
| GMM tied | 6 | 0.114265 | 2.238304 | 3830703.4 | 9.10 |
| GMM tied | 7 | 0.051085 | 2.938003 | 3809571.3 | 18.80 |
| GMM tied | 8 | 0.054318 | 2.507003 | 3778746.6 | 28.04 |
| GMM full | 2 | 0.161696 | 2.524221 | 3251546.4 | 8.51 |
| GMM full | 3 | 0.041610 | 3.316212 | 3097067.9 | 13.65 |
| GMM full | 4 | 0.036015 | 2.579071 | 3033003.6 | 16.92 |
| GMM full | 5 | 0.040492 | 2.786326 | 2984610.1 | 27.51 |
| GMM full | 6 | 0.009294 | 3.281162 | 2942174.0 | 39.06 |
| GMM full | 7 | 0.011024 | 3.192137 | 2872600.2 | 47.04 |
| GMM full | 8 | 0.015112 | 3.110801 | 2887400.2 | 40.01 |

![Khảo sát k và covariance](figures/fig_style_clustering_grid.png)

*Hình 39. A/B: Silhouette và Davies–Bouldin trên cùng mẫu validation, cùng full12. C: BIC train của GMM trong cùng biểu diễn12 biến. D: thời gian fit theo đồng hồ thực, gồm các khởi tạo n_init. Mỗi điểm là một lượt seed42, không có error bar. Hình183mm, PDF vector/PNG300dpi.*

[PDF vector](figures/fig_style_clustering_grid.pdf).

Cấu hình đại diện: full_k-means_none_k3_s42; full_gmm_full_k2_s42.

#### Hai ablation ghép theo seed

A1: A0/A1 cùng common11 không chứa distinct. A2: A0/A2 cùng common10 không chứa hai concentration. Delta là ablation trừ A0 trong đúng không gian chung của cặp; không so trực tiếp delta giữa hai không gian. ARI dùng toàn validation. Eta² là between-cluster SS / total SS của log1p(n_orders), thống kê mô tả về liên hệ nhãn với độ dài lịch sử, không là tiêu chí chọn.

| Thuật toán | Ablation | Seed | S(A0) chung | S(ablation) chung | Delta S | ARI với A0 | Eta² A0 | Eta² ablation |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| K-means | no_distinct | 42 | 0.154144 | 0.154371 | +0.000227 | 0.846804 | 0.422149 | 0.390417 |
| K-means | no_distinct | 43 | 0.154252 | 0.154086 | -0.000165 | 0.846664 | 0.422203 | 0.389871 |
| K-means | no_distinct | 44 | 0.154218 | 0.153981 | -0.000236 | 0.849956 | 0.422541 | 0.388694 |
| K-means | no_concentration | 42 | 0.183199 | 0.187796 | +0.004597 | 0.792391 | 0.422149 | 0.355711 |
| K-means | no_concentration | 43 | 0.183238 | 0.187868 | +0.004630 | 0.792474 | 0.422203 | 0.355298 |
| K-means | no_concentration | 44 | 0.183351 | 0.187796 | +0.004445 | 0.793956 | 0.422541 | 0.355506 |
| GMM | no_distinct | 42 | 0.152317 | 0.152039 | -0.000278 | 0.992205 | 0.571662 | 0.568775 |
| GMM | no_distinct | 43 | 0.152317 | 0.152039 | -0.000278 | 0.992205 | 0.571662 | 0.568775 |
| GMM | no_distinct | 44 | 0.152317 | 0.152039 | -0.000278 | 0.992205 | 0.571662 | 0.568775 |
| GMM | no_concentration | 42 | 0.149718 | 0.149586 | -0.000131 | 0.998829 | 0.571662 | 0.571704 |
| GMM | no_concentration | 43 | 0.149718 | 0.149586 | -0.000131 | 0.998829 | 0.571662 | 0.571704 |
| GMM | no_concentration | 44 | 0.149718 | 0.149586 | -0.000131 | 0.998829 | 0.571662 | 0.571704 |

![Hai ablation và mức gắn với lịch sử](figures/fig_style_clustering_ablations.png)

*Hình40. A/B: delta Silhouette common11/common10 khi bỏ distinct/hai concentration. C: eta² lịch sử theo A0/A1/A2. D: ARI ablation so A0 cùng seed. Các điểm nhỏ là ba seed42/43/44; điểm lớn và thanh là median/Q1–Q3. Các điểm trùng có thể chồng nhau. Không kiểm định hoặc suy ra CI. Hình183mm.*

[PDF vector](figures/fig_style_clustering_ablations.pdf).

#### Độ nhạy khởi tạo

| Thuật toán | Biến thể | ARI median [Q1–Q3] |
|---|---|---:|
| K-means | full | 0.995544 [0.994393–0.996383] |
| K-means | no_distinct | 0.995723 [0.994085–0.996057] |
| K-means | no_concentration | 0.995550 [0.995296–0.997440] |
| GMM | full | 1.000000 [1.000000–1.000000] |
| GMM | no_distinct | 1.000000 [1.000000–1.000000] |
| GMM | no_concentration | 1.000000 [1.000000–1.000000] |

Mỗi hàng gồm ba cặp seed từ ba lượt fit cùng toàn train. Các cặp dùng chung lượt fit; không coi là ba mẫu độc lập để kiểm định. Đây là độ nhạy khởi tạo, không phải resampling stability.

#### Profile cấu hình đại diện seed42 ở đơn vị gốc

| Model | Cụm | n | Tỷ trọng (%) | Mean gap median | Mean basket median | Distinct median | Reorder median | n_orders median |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| full_k-means_none_k3_s42 | 0 | 11738 | 37.95 | 19.0000 | 8.3333 | 35.0000 | 0.2857 | 5.0000 |
| full_k-means_none_k3_s42 | 1 | 13449 | 43.48 | 10.9500 | 11.4643 | 91.0000 | 0.6016 | 19.0000 |
| full_k-means_none_k3_s42 | 2 | 5744 | 18.57 | 15.4686 | 4.2717 | 17.0000 | 0.6599 | 8.0000 |
| full_gmm_full_k2_s42 | 0 | 11066 | 35.78 | 19.5000 | 8.6667 | 27.0000 | 0.3333 | 4.0000 |
| full_gmm_full_k2_s42 | 1 | 19865 | 64.22 | 12.5000 | 9.1111 | 70.0000 | 0.5758 | 15.0000 |

Reorder trình bày dạng tỷ lệ [0,1]. Profile đầy đủ cho cả37 lượt gồm mean,median,Q1,Q3,n,tỷ trọng của 12 scalar,4 context và31 tỷ lệ profiling.

#### Artifact và tái lập

- [summary.json](../artifacts/style_clustering/summary.json)
- [metrics.csv](../artifacts/style_clustering/metrics.csv)
- [ablation_pairs.csv](../artifacts/style_clustering/ablation_pairs.csv)
- [initialization_pairs.csv](../artifacts/style_clustering/initialization_pairs.csv)
- [selected_seed_metrics.csv](../artifacts/style_clustering/selected_seed_metrics.csv)
- [cluster_profiles.csv](../artifacts/style_clustering/cluster_profiles.csv)
- [selected_validation_labels.csv](../artifacts/style_clustering/selected_validation_labels.csv)
- [analysis_manifest.json](../artifacts/style_clustering/analysis_manifest.json)
- [prepared/manifest.json](../artifacts/style_clustering/prepared/manifest.json)
- [prepared/scaler.joblib](../artifacts/style_clustering/prepared/scaler.joblib)

Mỗi thư mục runs/<run_id> lưu model.joblib,labels.npy,posterior.npz, scores.npz,metrics.json và checkpoint.json có hash. Ma trận CSV/NPY và IDs nằm trong prepared/. Chuẩn bị dữ liệu: 15.52s; tổng thời gian fit ghi nhận cho37 model: 353.21s. Pilot là ba model trong grid, không tính/chạy lặp thêm.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/prepare_style_clustering.py
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_style_clustering.py --phase all
MPLCONFIGDIR=/tmp/instacart-matplotlib .venv/bin/python src/summarize_style_clustering.py
.venv/bin/python src/write_style_clustering_report.py
```

<!-- style-clustering-results:end -->

<!-- full12-weighting-pilot:start -->
### 25.1. Full12 weighting — pilot trên inner train

Cấu hình: E3, StandardScaler fit trên inner-fit; seed 42; k=3; K-means n_init=10; GMM n_init=5. Có 8 K-means và 2 GMM (full, diag). Official train: 144.346 khách; inner-fit: 115.476; inner-screen: 28.870; mẫu scoring cố định: 5.000. Validation và test không được đánh giá.

Reliability: cùng 35.425 khách official train có ít nhất 20 đơn prior, tính lại 12 feature tại prefix 5/10/20; prefix20 là mốc tham chiếu. recent_reorder_rate dùng tương ứng 4/5/5 đơn hợp lệ gần nhất, loại đơn đầu. 11 feature dùng order cache; distinct_products dùng một lượt prior-items cho mỗi lần build cache. Parquet có 106.275 hàng, kiểm tra round-trip bằng nhau.

Prior-items: 32.434.489 dòng, 33 chunk; 7.234.103 dòng thuộc cohort trong 20 đơn đầu; 64 partition. Trên 2.036 khách có đúng 20 đơn, sai khác tuyệt đối lớn nhất giữa prefix20 và cache feature cũ cho 11 feature là 0.

| Phép đo | Giá trị |
|---|---:|
| Tiền xử lý/cache, tổng đo thực tế | 26.18 s |
| Model phase, tổng đo thực tế | 51.66 s |
| Hội tụ | 10/10 |
| Peak process-tree RSS, lấy mẫu 0,25 s | 0.842 GiB |
| Peak distance cache hoạt động | 0.559 GiB |
| Giới hạn distance cache | 2 GiB |
| Giới hạn RSS / RAM hệ thống | 60% |
| RSS đo được / RAM hệ thống | 10.96% |

| Ma trận | Số lượt fit | Trạng thái |
|---|---:|---|
| Tier 1 trước deduplication | 768 | Manifest |
| Tier 1 duy nhất | 760 (714 K-means, 46 GMM) | 10 pilot hoàn thành; 750 còn lại |
| Tier 2 | Tối đa 345 | Chưa khóa adaptive/shortlist; 0 lượt chạy |
| Tier 3 | 0 | Chưa chạy |

Dự báo theo giả định trong execution_budget.json: toàn Tier 1 37.13 phút; kịch bản Tier 2 tại trần lượt fit 23.01 phút. Chỉ đo trực tiếp k=3 và GMM full/diag; các cấu hình còn lại được ngoại suy.

Artifact: `artifacts/full12_feature_weighting/pilot/summary.md`, `experiment_manifest.json`, `execution_budget.json`, `pilot_metrics.csv`, `feature_reliability.csv`, `truncated_history_features.parquet`. Parquet: 2,846,076 bytes. Các metric theo model và phân vị sai khác theo feature nằm trong CSV. Chưa chốt bộ feature cuối.
<!-- full12-weighting-pilot:end -->

<!-- full12-tier1-readiness:start -->
### 25.2. Kiểm tra runner Tier 1 và resume checkpoint pilot

Input: cache Full12 E3/StandardScaler inner-fit-only trong
`artifacts/full12_feature_weighting/pilot/`; inner-fit 115.476 khách,
inner-screen 28.870 khách, scoring 5.000 khách; seed 42.
Runner: `src/run_full12_weighting_tier1.py`.

| Phép kiểm tra | Kết quả |
|---|---:|
| Canonical Tier 1 | 760 lượt |
| Feature representations | 102 |
| Checkpoint pilot tương thích | 10/10 |
| Lượt còn lại trong manifest | 750 |
| Fit mới trên dữ liệu nghiên cứu trong bước này | 0 |
| Fit trong nhánh kiểm tra resume, cả hai hàm fit bị khóa | 0 |
| Native distance build trong nhánh kiểm tra resume | 0 |
| Pytest toàn dự án | 82 passed |

Audit đối soát source/cache hash, inner IDs và thứ tự hàng, scaler và ma trận
đã lưu, canonical key, dependency version, lớp/tham số estimator; predict lại
10 model trên toàn inner-screen. Silhouette và DBI trên native/R0/R1 được tính
lại và khớp artifact với rtol=1e-10, atol=1e-12. Hash checkpoint producer giữ nguyên.

Fixture test kiểm tra shared distance giữa các k, kết quả khớp đường thực thi
pilot, checkpoint hỏng, audit khác protocol, gián đoạn và resume, iteration limit,
worker subprocess, file lock và dừng worker khi vượt giới hạn RAM/thời gian.
Ruff và compileall hoàn tất thành công.

Output mới: `artifacts/full12_feature_weighting/tier1/experiment_manifest.json`,
`fit_ledger.csv`, `metrics.csv`, `pilot_compatibility.json`,
`resume_verification.json`, `runner_readiness.json`.
Batch 750 lượt còn lại, Tier 2 và Tier 3 chưa chạy; validation/test chưa đánh giá
trong bước này. Hướng dẫn vận hành: `docs/full12-tier1-runner.md`.
<!-- full12-tier1-readiness:end -->

<!-- full12-tier1-completion:start -->
### 25.3. Tier 1 — hoàn tất 760 lượt canonical

714 K-means và 46 GMM; 10 checkpoint pilot tái sử dụng và 750 lượt fit mới. Complete=760, failed=0, pending=0; 760/760 hội tụ. Inner-fit=115.476, inner-screen=28.870, scoring=5.000 khách; seed42. Tier 2/Tier 3 chưa chạy; validation/test chưa được đánh giá trong Tier 1.

Thời gian batch: 1858.48 s (30.97 phút); peak process-tree RSS: 0.954 GiB, lấy mẫu 0,25 s. Peak distance cache: 600,000,384 bytes. 102 representation jobs; 100 native distance builds.

Đối soát 760 checkpoint và 2.280 hash payload; kích thước/miền nhãn, histogram cụm, cấu hình, cohort và metric CSV khớp checkpoint. Audit không gọi fit mới.

Các hàng dưới đây là các cấu hình mô tả, chưa là shortlist. S_native dùng không gian riêng của model; S_R0 và S_R1 dùng cùng hai reference Full12 W0/W4 trên cùng mẫu 5.000 khách. Eta² là between/total sum of squares của log1p(n_orders) trên inner-screen.

| Cấu hình | Thuật toán | k | S_native | S_R0 | S_R1 | Eta² history |
|---|---|---:|---:|---:|---:|---:|
| Full12 W0 | KMeans | 2 | 0.171318 | 0.171318 | 0.186676 | 0.444849 |
| Full12 W0 | KMeans | 3 | 0.170490 | 0.170490 | 0.182070 | 0.425507 |
| Full12 W4 | KMeans | 3 | 0.182522 | 0.165032 | 0.182522 | 0.464663 |
| Bỏ distinct_products | KMeans | 3 | 0.150056 | 0.164489 | 0.169457 | 0.390519 |
| Bỏ hai concentration | KMeans | 3 | 0.183126 | 0.161884 | 0.170809 | 0.353052 |
| Bỏ distinct và hai concentration | KMeans | 3 | 0.164012 | 0.153387 | 0.156340 | 0.294847 |
| Representative5_35 | KMeans | 2 | 0.269514 | 0.170580 | 0.205130 | 0.144485 |
| Full12 W0 | GMM full | 2 | 0.161619 | 0.161619 | 0.170212 | 0.575343 |

Representative5_35 gồm gap_iqr, mean_basket, distinct_products, basket_jaccard_mean và hour_concentration.

Nguồn: `artifacts/full12_feature_weighting/tier1/metrics.csv`, `experiment_manifest.json`, `execution_state.json`, `completion_audit.json`. Tổng hợp: `screening_summary.json`, `screening_overview.csv`. Common-pair analysis, profiling, adaptive sets và shortlist chưa xuất trong bước này.
<!-- full12-tier1-completion:end -->

<!-- full12-tier2-selection:start -->
### 25.4. Phân tích Tier 1 và specification adaptive/shortlist

Correlation/PCA fit trên inner-fit115.476; profile/ARI trên inner-screen28.870;
reference Silhouette trên cùng5.000 scoring IDs. Không đánh giá validation/test.
25 tập con,175 phân hoạch nội nhóm và144 common-pair comparisons
(126 K-means,18 GMM). Geometry dùng toàn12.497.500 cặp của5.000 khách;
PC1 explained variance ratio: G1=0.570981, G2=0.564336, G3=1.000000, G4=0.807855, G5=0.458463. G3 có một biến.

Spearman reorder–recent raw inner-fit: 0.934206.
Geometry Spearman G4: reorder+Jaccard=0,9547, recent+Jaccard=0,9712.
Các giá trị không là kiểm định giả thuyết hoặc feature importance độc lập.
Bỏ recent tại k2: delta S_common K-means=+0.024137,
GMM full=-0.041970; cùng thuật toán/k/seed trong mỗi cặp.

Measurement: 201.02s;
peak RSS1.039GiB,
0 clustering fit mới;5 PCA fits không whitening. Profile chứa12 raw scalars,
4 context,31 tỷ lệ và99 cấu hình global tại k2.

Specification:20 adaptive sets × W0/W4 ×7k=280 canonical configs;
28 reuse Tier1,252 adaptive fits mới chưa chạy. Confirmation tối đa15 và
resampling tối đa50; max317 fit mới trước reuse confirmation/resampling.
Anchor confirmation k2. Ba slot đã bind: Full12W0 KMeans, Full12W4 KMeans,
Representative5_35 KMeans. Hai slot adaptive/GMM được bind theo quy tắc sau adaptive.

![Within-group correlations and PC1](figures/fig_full12_intragroup_diagnostics.png)

Correlation Spearman raw; PCA trên E3/StandardScaler inner-fit, n=115.476.
G3 một chiều; PC1=100% không cung cấp phép chọn giữa nhiều feature.

![Matched ablations](figures/fig_full12_global_ablation.png)

Điểm K-means:7 giá trị k2..8, median/IQR mô tả theo k; GMM full:k2.
Delta so Full12 cùng thuật toán/k/seed; common reference là các cột giữ lại
của từng cặp. Không có p-value hoặc CI; không xếp hạng các common spaces khác nhau.

![Fixed-reference tradeoffs](figures/fig_full12_reference_tradeoffs.png)

K-means k2, n_scoring=5.000 và n_history=28.870;77 global representations,
gồm Full12W0, W1–W4,54 Representative5 và18 global ablations.

![Prefix difference distributions](figures/fig_full12_prefix_differences.png)

ECDF delta prefix5/10 trừ prefix20 trên cùng35.425 khách official train≥20 đơn;
trục x dùng đơn vị gốc từng feature. Prefix20 là reference; không tách riêng
tác động lượng lịch sử, thay đổi thời gian và tính tích lũy.

Nguồn và thiết kế: `artifacts/full12_feature_weighting/selection/`,
`docs/plans/full12_tier2_locked_spec.md`. Chưa fit Tier2/Tier3 hoặc chọn feature cuối.
<!-- full12-tier2-selection:end -->

## 26. File sinh ra

| Đường dẫn                                                     | Nội dung                                                              |
| ------------------------------------------------------------- | --------------------------------------------------------------------- |
| `data/orders_prior.csv`                                       | Đơn hàng `eval_set == prior`                                          |
| `data/orders_train.csv`                                       | Đơn hàng `eval_set == train`                                          |
| `data/orders_test.csv`                                        | Đơn hàng `eval_set == test`                                           |
| `docs/figures/fig_eval_split.png` · `.pdf`                    | Figure 1 — số đơn theo eval_set                                       |
| `docs/figures/fig_missing.png` · `.pdf`                       | Figure 2 — tỉ lệ missing theo cột                                     |
| `docs/figures/fig_orders_per_customer.png` · `.pdf`           | Figure 3 — phân phối số đơn / khách                                   |
| `docs/figures/fig_order_timing.png` · `.pdf`                  | Figure 4 — ngày và giờ đặt hàng                                       |
| `docs/figures/fig_days_since_prior.png` · `.pdf`              | Figure 5 — khoảng cách giữa các đơn                                   |
| `docs/figures/fig_basket_size.png` · `.pdf`                   | Figure 6 — kích thước giỏ hàng                                        |
| `docs/figures/fig_basket_variation.png` · `.pdf`              | Figure 7 — biến động kích thước giỏ                                   |
| `docs/figures/fig_top_products.png` · `.pdf`                  | Figure 8 — sản phẩm phổ biến                                          |
| `docs/figures/fig_top_groups.png` · `.pdf`                    | Figure 9 — department/aisle phổ biến                                  |
| `docs/figures/fig_popularity_longtail.png` · `.pdf`           | Figure 10 — long-tail sản phẩm                                        |
| `docs/figures/fig_customer_diversity.png` · `.pdf`            | Figure 11 — đa dạng sản phẩm theo khách                               |
| `docs/figures/fig_reorder_products.png` · `.pdf`              | Figure 12 — mua lại theo sản phẩm                                     |
| `docs/figures/fig_reorder_groups.png` · `.pdf`                | Figure 13 — mua lại theo department/aisle                             |
| `docs/figures/fig_purchase_frequency_repurchase.png` · `.pdf` | Figure 14 — tần suất mua và mua lại                                   |
| `docs/figures/fig_recency_repurchase.png` · `.pdf`            | Figure 15 — recency và mua lại                                        |
| `docs/figures/fig_product_pairs.png` · `.pdf`                 | Figure 16 — cặp sản phẩm cùng đơn                                     |
| `docs/figures/fig_dataset_overview.png` · `.pdf`              | Figure 17 — quy mô bảng và số thực thể                                |
| `docs/figures/fig_department_popularity.png` · `.pdf`         | Figure 18 — độ phổ biến theo department                               |
| `docs/figures/fig_first_in_cart.png` · `.pdf`                 | Figure 19 — sản phẩm vào giỏ đầu tiên                                 |
| `docs/figures/fig_basket_by_time.png` · `.pdf`                | Figure 20 — kích thước giỏ theo ngày/giờ                              |
| `docs/figures/fig_customer_profile.png` · `.pdf`              | Figure 21 — hồ sơ khách hàng                                          |
| `docs/figures/fig_customer_segments.png` · `.pdf`             | Figure 22 — nhóm hành vi khách hàng                                   |
| `docs/figures/fig_reorder_rate.png` · `.pdf`                  | Figure 23 — tỉ lệ mua lại theo order_number và ngày                   |
| `docs/figures/fig_department_pairs.png` · `.pdf`              | Figure 24 — cặp department cùng giỏ                                   |
| `docs/figures/fig_support_vs_lift.png` · `.pdf`               | Figure 25 — support và lift của cặp sản phẩm                          |
| `docs/figures/fig_customer_embeddings.png` · `.pdf`          | Figure 26 — PCA, t-SNE, UMAP và hai chỉ số ở đơn vị gốc               |
| `docs/figures/fig_customer_clustering_feature_distributions.png` · `.pdf` | Figure 27 — histogram và boxplot của bốn đặc trưng |
| `docs/figures/fig_kmeans_silhouette.png` · `.pdf`               | Figure 28 — Silhouette theo cụm cho K-means `k=2` và `k=3`             |
| `docs/figures/fig_kmeans_pca.png` · `.pdf`                      | Figure 29 — PCA tô màu và đổi ký hiệu theo nhãn K-means                |
| `docs/summary.json`                                           | Tóm tắt số liệu EDA cơ bản dạng JSON                                  |
| `docs/behavior_summary.json`                                  | Số liệu hành vi mua hàng dạng JSON (mục 3–7)                          |
| `docs/product_summary.json`                                   | Số liệu sản phẩm dạng JSON (mục 8–12)                                 |
| `docs/repeat_summary.json`                                    | Số liệu tần suất/recency/mua lại dạng JSON (mục 13–14)                |
| `docs/cooccurrence_summary.json`                              | Số liệu cặp sản phẩm cùng đơn dạng JSON (mục 15)                      |
| `docs/catalog_summary.json`                                   | Số liệu quy mô bảng, department, giỏ đầu dạng JSON (mục 0, 16–17)     |
| `docs/customer_summary.json`                                  | Số liệu giỏ theo thời điểm, khách hàng, mua lại dạng JSON (mục 18–21) |
| `docs/association_summary.json`                               | Số liệu cặp department và support–lift dạng JSON (mục 22–23)          |
| `docs/customer-embeddings-report.md` · `.pdf`                 | Báo cáo trực quan khách hàng với Hình 26 và Hình 27 (mục 24)           |
| `docs/customer_embeddings_summary.json`                       | Cấu hình và số liệu trực quan hồ sơ khách hàng (mục 24)               |
| `docs/customer_feature_distributions_summary.json`            | Thống kê phân phối của bốn đặc trưng phân cụm (mục 24)                |
| `artifacts/customer_split.csv`                                | Tập được gán cho từng `user_id`                                      |
| `artifacts/customer_embeddings.csv`                           | Bốn đặc trưng gốc và tọa độ ba phép chiếu của từng khách trong mẫu   |
| `artifacts/customer_clustering_features_scaled.csv`           | Tập và bốn đặc trưng đã chuẩn hóa của từng khách                      |
| `artifacts/kmeans_search.json`                                | Cấu hình, Silhouette và kích thước từng cụm cho K-means `k=2–8`      |
| `artifacts/kmeans_plot_data.csv`                              | Tọa độ PCA, nhãn và Silhouette của mẫu `validation` cho `k=2`, `k=3` |
| `artifacts/kmeans_cluster_profiles.csv`                       | Hồ sơ cụm ở đơn vị gốc cho toàn bộ tập `validation`                  |
| `docs/kmeans_diagnostics_summary.json`                        | Cấu hình hai hình, Silhouette và phương sai PCA (mục 24)              |
| `src/analysis.py`                                             | Script tính số liệu (tách file, missing, distribution)                |
| `src/figures_paper.py`                                        | Script vẽ Figure 1–2                                                  |
| `src/eda_behavior.py`                                         | Script tính số liệu và vẽ Figure 3–7                                  |
| `src/eda_products.py`                                         | Script tính số liệu và vẽ Figure 8–13                                 |
| `src/eda_repeat.py`                                           | Script tính tần suất/recency và vẽ Figure 14–15                       |
| `src/eda_cooccurrence.py`                                     | Script tính cặp sản phẩm cùng đơn và vẽ Figure 16                     |
| `src/eda_catalog.py`                                          | Script tính số liệu và vẽ Figure 17–19                                |
| `src/eda_customers.py`                                        | Script tính số liệu và vẽ Figure 20–23                                |
| `src/eda_association.py`                                      | Script tính số liệu và vẽ Figure 24–25                                |
| `src/visualize_customer_embeddings.py`                       | Script tính phép chiếu và vẽ Figure 26                               |
| `src/visualize_customer_feature_distributions.py`             | Script tính thống kê và vẽ Figure 27                                |
| `artifacts/gmm_comparison.json` · `gmm_comparison_metrics.csv` | Cấu hình và chỉ số của 28 GMM cùng 7 K-means |
| `artifacts/gmm_cluster_profiles.csv` | Hồ sơ cụm cho K-means và hai cách lấy cấu hình GMM |
| `artifacts/gmm_validation_assignments.csv` | Nhãn, max posterior và entropy trên validation |
| `artifacts/gmm_comparison_plot_data.csv` | Tọa độ PCA, nhãn, Silhouette và posterior của mẫu chung |
| `docs/figures/fig_gmm_partition_search.png` · `.pdf` | Hình 30 — chỉ số phân hoạch và thời gian fit |
| `docs/figures/fig_gmm_density_search.png` · `.pdf` | Hình 31 — BIC, AIC, log-likelihood và entropy |
| `docs/figures/fig_gmm_selected_diagnostics.png` · `.pdf` | Hình 32 — Silhouette và PCA của hai thuật toán |
| `docs/figures/fig_gmm_posteriors.png` · `.pdf` | Hình 33 — phân phối posterior và entropy |
| `docs/gmm_figures_summary.json` | Nguồn, kích thước và SHA-256 của hình GMM |
| `src/run_gmm_comparison.py` · `src/visualize_gmm_comparison.py` | Chạy thí nghiệm và tái tạo Hình 30–33 |
| `docs/figures/fig_rules_benchmark.png` · `.pdf` | Hình 40 — so sánh Apriori và FP-Growth |
| `docs/rules_benchmark.json` | Thời gian, RAM, số tập phổ biến từng lần chạy (mục 34) |
| `src/benchmark_rules.py` | Script so sánh Apriori – FP-Growth và vẽ Hình 40 |
| `src/mine_rules.py` | Script khai phá luật và xuất bảng luật, giỏ đánh giá (mục 35) |
| `artifacts/association/v1/` | Bảng luật, top sản phẩm, giỏ đánh giá, `run_config.json` (mục 35; không commit) |
| `src/evaluate_recommendation.py` | Script đánh giá gợi ý trên validation/test (mục 36) |
| `artifacts/association/v1/recommendation/` | `validation.json`, `test.json`, giỏ đã ẩn và kết quả từng giỏ (mục 36; không commit) |

> Ghi chú: bản `.pdf` là vector, dùng để chèn thẳng vào báo cáo LaTeX/Word; bản `.png` (300 DPI) để xem nhanh trong Markdown.


### Mã LaTeX chèn figure (nếu cần)

```latex
\begin{figure}[t]
    \centering
    \includegraphics[width=\linewidth]{figures/fig_orders_per_customer.pdf}
    \caption{Phân phối số đơn hàng trên mỗi khách hàng (A: histogram; B: ECDF).}
    \label{fig:orders_per_customer}
\end{figure}
```

<!-- full12-tier2-report:start -->

## 25.5 Tier2 adaptive, confirmation và resampling

Adaptive screening: 280 cấu hình canonical (28 reuse Tier1; 252 fit mới), K-means k=2..8,
seed42; inner-fit115.476 khách, dự đoán inner-screen28.870 khách; metric mẫu cố định5.000 khách.
Confirmation: 5 slot × seed42/43/44 trên train144.346 và validation30.931; mẫu validation cố định
5.000. Resampling: 5 slot ×10 membership chung, mỗi tập115.476 khách, sampling seed42..51,
model seed42. Test không được dùng.
Thời gian Tier2 đo được: 5845.1s; tổng thời gian từ pilot + Tier1 +
selection + Tier2: 7987.2s / 14.400s. Peak process-tree RSS: 
0.807GiB. Independent replay verified
345 predictions; zero-refit resume checked
80 jobs.

### Adaptive tại anchor k=2

| alpha | candidate_id | feature_count | R0 | R1 | eta2 | min_cluster_pct |
|---|---|---|---|---|---|---|
| W0 | A01 | 7 | 0.161810 | 0.195587 | 0.112509 | 36.782127 |
| W0 | A02 | 8 | 0.162322 | 0.196209 | 0.112808 | 36.657430 |
| W0 | A03 | 8 | 0.163157 | 0.197083 | 0.140087 | 38.392795 |
| W0 | A04 | 8 | 0.163317 | 0.196549 | 0.169769 | 40.290959 |
| W0 | A05 | 8 | 0.169098 | 0.203166 | 0.170373 | 38.853481 |
| W0 | A06 | 8 | 0.166956 | 0.200699 | 0.143293 | 37.561483 |
| W0 | A07 | 9 | 0.159479 | 0.154756 | 0.343382 | 46.979564 |
| W0 | A08 | 9 | 0.171985 | 0.205264 | 0.207572 | 39.553169 |
| W0 | A09 | 10 | 0.160071 | 0.154970 | 0.339306 | 46.259092 |
| W0 | A10 | 6 | 0.146165 | 0.168872 | 0.045455 | 37.419467 |
| W0 | A11 | 6 | 0.158161 | 0.189694 | 0.083095 | 35.999307 |
| W0 | A12 | 6 | 0.160523 | 0.194293 | 0.112948 | 37.194319 |
| W0 | A13 | 6 | 0.165098 | 0.203716 | 0.122727 | 34.035331 |
| W0 | A14 | 10 | 0.172076 | 0.205315 | 0.208830 | 39.598199 |
| W0 | A15 | 9 | 0.168903 | 0.200085 | 0.157878 | 38.378940 |
| W0 | A16 | 10 | 0.174509 | 0.206204 | 0.277794 | 42.251472 |
| W0 | A17 | 9 | 0.162750 | 0.196666 | 0.140046 | 38.524420 |
| W0 | A18 | 9 | 0.150500 | 0.136750 | 0.275274 | 47.845514 |
| W0 | A19 | 11 | 0.174554 | 0.206425 | 0.274593 | 42.105992 |
| W0 | A20 | 11 | 0.174058 | 0.204423 | 0.309077 | 43.591964 |
| W4 | A01 | 7 | 0.165574 | 0.202486 | 0.126837 | 35.192241 |
| W4 | A02 | 8 | 0.167733 | 0.205088 | 0.137800 | 34.340145 |
| W4 | A03 | 8 | 0.163926 | 0.201225 | 0.180922 | 39.570488 |
| W4 | A04 | 8 | 0.165162 | 0.202454 | 0.198556 | 40.457222 |
| W4 | A05 | 8 | 0.170270 | 0.207399 | 0.164413 | 36.868722 |
| W4 | A06 | 8 | 0.168609 | 0.205044 | 0.146485 | 35.975061 |
| W4 | A07 | 9 | 0.164197 | 0.200876 | 0.218504 | 41.718046 |
| W4 | A08 | 9 | 0.170362 | 0.207230 | 0.164302 | 36.858330 |
| W4 | A09 | 10 | 0.165362 | 0.203017 | 0.292375 | 44.094215 |
| W4 | A10 | 6 | 0.164381 | 0.176144 | 0.010428 | 20.478005 |
| W4 | A11 | 6 | 0.164770 | 0.200098 | 0.105723 | 34.149636 |
| W4 | A12 | 6 | 0.164522 | 0.202393 | 0.179949 | 37.984067 |
| W4 | A13 | 6 | 0.162264 | 0.198591 | 0.084335 | 32.843782 |
| W4 | A14 | 10 | 0.171159 | 0.208596 | 0.195112 | 37.471424 |
| W4 | A15 | 9 | 0.169801 | 0.205464 | 0.164139 | 36.096294 |
| W4 | A16 | 10 | 0.169800 | 0.206292 | 0.235024 | 41.267752 |
| W4 | A17 | 9 | 0.165179 | 0.204712 | 0.231192 | 40.976793 |
| W4 | A18 | 9 | 0.063060 | 0.052355 | 0.004092 | 41.420159 |
| W4 | A19 | 11 | 0.169100 | 0.206875 | 0.309348 | 43.924489 |
| W4 | A20 | 11 | 0.168574 | 0.205831 | 0.332556 | 44.849325 |

### Confirmation, từng seed

| Slot | Seed | Fit n | Validation n | Score n | S_R0 | S_R1 | History eta² | Fit seconds |
|---|---|---|---|---|---|---|---|---|
| S1 | 42 | 144346 | 30931 | 5000 | 0.171605 | 0.187312 | 0.449389 | 6.658525 |
| S1 | 43 | 144346 | 30931 | 5000 | 0.171475 | 0.186844 | 0.452309 | 1.536651 |
| S1 | 44 | 144346 | 30931 | 5000 | 0.171560 | 0.185739 | 0.451927 | 1.534910 |
| S2 | 42 | 144346 | 30931 | 5000 | 0.169790 | 0.206011 | 0.367437 | 5.879298 |
| S2 | 43 | 144346 | 30931 | 5000 | 0.169776 | 0.205952 | 0.368857 | 0.836614 |
| S2 | 44 | 144346 | 30931 | 5000 | 0.170157 | 0.206381 | 0.367157 | 0.383589 |
| S3 | 42 | 144346 | 30931 | 5000 | 0.172061 | 0.207082 | 0.142352 | 8.582696 |
| S3 | 43 | 144346 | 30931 | 5000 | 0.172004 | 0.207072 | 0.141630 | 1.557040 |
| S3 | 44 | 144346 | 30931 | 5000 | 0.172004 | 0.207072 | 0.141777 | 58.092758 |
| S4 | 42 | 144346 | 30931 | 5000 | 0.174706 | 0.208682 | 0.207312 | 0.918460 |
| S4 | 43 | 144346 | 30931 | 5000 | 0.175081 | 0.209046 | 0.207108 | 85.458667 |
| S4 | 44 | 144346 | 30931 | 5000 | 0.174832 | 0.208805 | 0.208337 | 3.449883 |
| S5 | 42 | 144346 | 30931 | 5000 | 0.139497 | 0.158171 | 0.440207 | 16.802662 |
| S5 | 43 | 144346 | 30931 | 5000 | 0.139497 | 0.158171 | 0.440363 | 8.425195 |
| S5 | 44 | 144346 | 30931 | 5000 | 0.139497 | 0.158171 | 0.440207 | 5.556265 |

### Resampling stability so với full-train seed42

| slot | ARI_median | ARI_q1 | ARI_q3 | NMI_median | NMI_q1 | NMI_q3 |
|---|---|---|---|---|---|---|
| S1 | 0.989939 | 0.985568 | 0.993964 | 0.975448 | 0.965820 | 0.984696 |
| S2 | 0.994124 | 0.992384 | 0.994575 | 0.985433 | 0.981326 | 0.986401 |
| S3 | 0.993171 | 0.991254 | 0.994729 | 0.982330 | 0.978460 | 0.985216 |
| S4 | 0.993789 | 0.992852 | 0.996051 | 0.983709 | 0.981200 | 0.989120 |
| S5 | 0.993093 | 0.991933 | 0.993866 | 0.982018 | 0.979188 | 0.983614 |

### Matched K-means/GMM comparison (S4 và S5)

| Slot | Seed | S_R0 | S_R1 | DBI_R0 | DBI_R1 | History eta² |
|---|---|---|---|---|---|---|
| S4 | 42 | 0.174706 | 0.208682 | 2.221995 | 1.870417 | 0.207312 |
| S4 | 43 | 0.175081 | 0.209046 | 2.221851 | 1.870042 | 0.207108 |
| S4 | 44 | 0.174832 | 0.208805 | 2.221537 | 1.869977 | 0.208337 |
| S5 | 42 | 0.139497 | 0.158171 | 2.566617 | 2.239442 | 0.440207 |
| S5 | 43 | 0.139497 | 0.158171 | 2.566617 | 2.239442 | 0.440363 |
| S5 | 44 | 0.139497 | 0.158171 | 2.566617 | 2.239442 | 0.440207 |

![Adaptive k=2 metrics](figures/fig_full12_tier2_adaptive.png)
Figure: 20 adaptive configurations per weight setting; scoring R0 silhouette by feature count.

![Initialization and resampling stability](figures/fig_full12_tier2_stability.png)
Figure: 10 shared resamples per slot; points are individual runs and boxes show median/IQR.

![Confirmation metrics by seed](figures/fig_full12_tier2_confirmation.png)
Figure: 3 confirmation seeds per slot; points are seeds and error bars show median/IQR.

Raw profiles gồm12 feature,4 context và31 hourly/weekday shares được lưu tại
`artifacts/full12_feature_weighting/tier2/validation_cluster_profiles.csv`; cluster label được
căn chỉnh theo full-train seed42 cho seed/resample profile summaries. Artifact metrics, canonical
IDs, fit/evaluation scope và checkpoint hashes ở `artifacts/full12_feature_weighting/tier2/`.
<!-- full12-tier2-report:end -->

<!-- plan01b-report:start -->

## 25.6 Plan01B — History-adjusted Representation: screening

Plan01B là vòng exploratory bổ sung sau Plan01. Đã ghi nhận14 screening outcomes:
7 checkpoint H1 tái sử dụng và7 lượt fit H2 mới (bao gồm pilot k2). K-means k2–8,
seed42, W0; inner-fit115.476, inner-screen28.870 và scoring sample5.000 như Plan01.
Cả7 H2 checkpoint có converged=true. Chưa có confirmation choice/checkpoint,
chưa dự đoán official validation trong các fit Plan01B; không dùng test.

H1 bỏ distinct_products, hour_concentration và weekday_concentration khỏi S4.
H2 thay chúng bằng expected_distinct_3_orders, hour_pairwise_concentration và
weekday_pairwise_concentration; giữ nguyên6 feature khác. Rarefaction tính chính
xác kỳ vọng union product ID của3 đơn lấy không hoàn lại. Pairwise concentration
là sum[n_j(n_j−1)]/[n(n−1)]. Log1p áp dụng mean_basket, basket_iqr và feature
rarefaction; các feature còn lại identity, rồi StandardScaler fit trên inner-fit.

### Cache và kiểm tra

Một pass prior-items: 32,434,489 dòng đọc,
27,528,382 dòng giữ cho train/validation; thời gian cache
81.811s. peak_partition_bytes được ghi là
117,884,211 bytes (tổng kích thước các file partition tạm
sau staging, không phải kích thước lớn nhất của một partition riêng lẻ).
128 brute-force checks có formula và enumeration khớp rtol/atol1e-12.

Runtime artifact ghi cumulative elapsed 143.526s;
peak_rss_bytes=444,964,864 của lượt CLI ghi runtime cuối cùng.
Trường peak này không phải maximum được tích lũy qua mọi stage. Không có số đo
I/O riêng trong runtime artifact. Reporting audit replay14 prediction arrays,
0 clustering fits; xác minh 4861 protected Plan01 payload hashes.

### Correlation với log1p(n_orders), inner-fit n=115.476

| feature | pearson | spearman |
|---|---|---|
| distinct_products | 0.684944 | 0.673056 |
| expected_distinct_3_orders | 0.058186 | 0.080774 |
| hour_concentration | -0.547516 | -0.614744 |
| hour_pairwise_concentration | -0.020329 | 0.179205 |
| weekday_concentration | -0.420720 | -0.453826 |
| weekday_pairwise_concentration | -0.021999 | 0.068662 |

### Screening tại cùng k2

| representation | silhouette_native | silhouette_R0 | silhouette_R1 | history_eta_squared | min_cluster_share | ARI_S4 |
|---|---|---|---|---|---|---|
| S1 | 0.171318 | 0.171318 | 0.186676 | 0.444849 | 0.474784 | 0.330120 |
| S3 | 0.269514 | 0.170580 | 0.205130 | 0.144485 | 0.354070 | 0.676572 |
| S4 | 0.206546 | 0.171985 | 0.205264 | 0.207572 | 0.395532 | 1.000000 |
| H1 | 0.197004 | 0.146165 | 0.168872 | 0.045455 | 0.374195 | 0.536211 |
| H2 | 0.205062 | 0.144557 | 0.167594 | 0.020643 | 0.352477 | 0.459029 |

min_cluster_share là tỷ trọng cụm nhỏ nhất trên28.870 inner-screen customers.
ARI_S4 so với S4 cùng k/seed/cohort. Native dùng biểu diễn của từng model;
R0/R1 là Full12 W0/W4 fixed references trên cùng5.000 scoring customers.

### H1/H2 theo k

| representation | k | silhouette_native | silhouette_R0 | silhouette_R1 | history_eta_squared | min_cluster_share | ARI_S4 |
|---|---|---|---|---|---|---|---|
| H1 | 2 | 0.197004 | 0.146165 | 0.168872 | 0.045455 | 0.374195 | 0.536211 |
| H1 | 3 | 0.171920 | 0.113313 | 0.133588 | 0.196651 | 0.254105 | 0.644389 |
| H1 | 4 | 0.192859 | 0.113937 | 0.134528 | 0.257878 | 0.150225 | 0.599547 |
| H1 | 5 | 0.185267 | 0.106262 | 0.119067 | 0.252768 | 0.083097 | 0.560544 |
| H1 | 6 | 0.186219 | 0.102788 | 0.112047 | 0.252502 | 0.072567 | 0.519083 |
| H1 | 7 | 0.169155 | 0.081971 | 0.088514 | 0.264737 | 0.069207 | 0.427706 |
| H1 | 8 | 0.162332 | 0.074631 | 0.078335 | 0.278968 | 0.061725 | 0.440485 |
| H2 | 2 | 0.205062 | 0.144557 | 0.167594 | 0.020643 | 0.352477 | 0.459029 |
| H2 | 3 | 0.135904 | 0.109637 | 0.129282 | 0.179783 | 0.266297 | 0.594220 |
| H2 | 4 | 0.135443 | 0.105823 | 0.121440 | 0.201906 | 0.074264 | 0.536455 |
| H2 | 5 | 0.123566 | 0.083143 | 0.091471 | 0.165414 | 0.069345 | 0.275792 |
| H2 | 6 | 0.135668 | 0.086849 | 0.098174 | 0.227793 | 0.063769 | 0.291835 |
| H2 | 7 | 0.142578 | 0.088901 | 0.098667 | 0.263155 | 0.042501 | 0.377808 |
| H2 | 8 | 0.140241 | 0.090250 | 0.096405 | 0.274553 | 0.041219 | 0.534488 |

### Reliability trên cùng C20 n=35.425

prefix20 là reference. Median absolute difference, signed median và signed IQR
có đơn vị của từng feature; distinct counts đo sản phẩm, concentration là tỷ lệ.

| feature | prefix | spearman | median_absolute_difference | signed_median | signed_iqr |
|---|---|---|---|---|---|
| distinct_products | 5 | 0.858799 | 45.000000 | -45.000000 | 40.000000 |
| hour_concentration | 5 | 0.308813 | 0.150000 | 0.150000 | 0.200000 |
| weekday_concentration | 5 | 0.430890 | 0.150000 | 0.100000 | 0.150000 |
| expected_distinct_3_orders | 5 | 0.903547 | 3.062281 | -0.259649 | 6.106140 |
| hour_pairwise_concentration | 5 | 0.376210 | 0.057895 | -0.005263 | 0.105263 |
| weekday_pairwise_concentration | 5 | 0.472070 | 0.073684 | -0.026316 | 0.152632 |
| distinct_products | 10 | 0.935957 | 26.000000 | -26.000000 | 27.000000 |
| hour_concentration | 10 | 0.542438 | 0.050000 | 0.050000 | 0.100000 |
| weekday_concentration | 10 | 0.654735 | 0.050000 | 0.050000 | 0.100000 |
| expected_distinct_3_orders | 10 | 0.957774 | 1.926316 | -0.072368 | 3.857895 |
| hour_pairwise_concentration | 10 | 0.661472 | 0.025731 | -0.002924 | 0.052632 |
| weekday_pairwise_concentration | 10 | 0.721476 | 0.036257 | -0.007018 | 0.070175 |

Các giá trị prefix20 so với chính nó có absolute difference0; bảng trên chỉ ghi
prefix5/10. Individual differences lưu trong prefix_differences.parquet.

### Conditional profiling, H2 k2 seed42

Median raw features trong từng cluster và exact n_orders cohort của inner-screen.
Bảng dưới trích cohort5/10/20; file gốc chứa mọi cohort cùng12 feature cũ và3
feature mới. n là cluster-cell count, cohort_n là tổng khách có cùng số prior
orders. Cluster IDs là định danh của riêng H2, không ánh xạ sang S4.

| n_orders | cluster | n | cohort_n | mean_basket | expected_distinct_3_orders | basket_jaccard_mean |
|---|---|---|---|---|---|---|
| 5 | 0 | 1374 | 2352 | 12.000000 | 29.600000 | 0.125047 |
| 5 | 1 | 978 | 2352 | 4.800000 | 11.350000 | 0.182292 |
| 10 | 0 | 705 | 1059 | 11.200000 | 27.666667 | 0.135843 |
| 10 | 1 | 354 | 1059 | 4.700000 | 11.112500 | 0.215795 |
| 20 | 0 | 291 | 414 | 11.250000 | 28.025439 | 0.139976 |
| 20 | 1 | 123 | 414 | 5.000000 | 12.206140 | 0.209061 |

Nguồn: artifacts/plan01b_history_adjusted/evaluation/ và features/;
reused native Silhouette lấy từ metrics checkpoint gốc vì cột native của reused
rows bị trống trong comparison_metrics.csv. Bảng bổ sung không sửa nguồn:
artifacts/plan01b_reporting/comparison_metrics_with_native.csv.
Audit: artifacts/plan01b_reporting/report_audit.json.
Script: src/publish_plan01b_report.py. Protocol Plan01/Tier2 không thay đổi.

<!-- plan01b-report:end -->

## 27. Plan02 — H2 representation and cluster tendency

Input binding: `artifacts/compact/plan02/inputs/h2_verified_v2/upstream.json` (SHA256 `2421035715cc349a4bcde0d3d8dc4a498f6df4f72c488b2a66d852a92f92309a`). Fit scope: train (144,346 users); evaluation scope: validation (30,931 users); distance metric sample: 5,000 IDs. Test access: false. Representation: H2 W0, ordered 9 features, `log1p` applied to `mean_basket`, `basket_iqr`, and `expected_distinct_3_orders`; StandardScaler fit on train only.

Official H2 confirmation: k=2, seeds 42/43/44. PCA used full SVD without whitening. The smallest component count at or above 90% variance was 7 of 9 (96.03%). PC1 correlation with `log1p(n_orders)` on train was 0.17466. For k=2–8, PCA90 paired ARI versus H2 ranged 0.9073–0.9925. Common-H2 Silhouette and Davies–Bouldin changes were small across the recorded grid. H2 was retained for Plan03; PCA90 was not selected.

| Measure | H2 result |
|---|---:|
| Hopkins, 30 seeds | median 1.0000; Q1–Q3 1.0000–1.0000; min–max 0.9997–1.0000; undefined 0/30 |
| VAT/iVAT | 3 runs; seeds 2100–2102; n=1,500 each |
| Real maximum Silhouette, k=2–8 | 0.2091 at k=2 |
| Uniform null maximum Silhouette | median 0.1583; Q1–Q3 0.1512–0.1637; 20/20 valid; tail estimate 1/21 |
| Gaussian null maximum Silhouette | median 0.1692; Q1–Q3 0.1629–0.1751; 20/20 valid; tail estimate 1/21 |
| Gap selected k | 2; one-SE rule |
| New clustering fits | 322 total: 14 PCA comparison + 308 real/null |
| Reused / failed clustering fits | 0 / 0 |
| Pilot | 23 measured fits; mean fit 1.125 s; peak RSS 539,532 KiB |

Common-H2 and historical R0/R1 scores use distinct geometries. Native scores are not directly comparable across geometries. Hopkins near one does not establish natural clusters. Null tail estimates are exploratory for fitted nulls. The evidence does not establish natural cluster structure. Preprocessing sensitivity and permutation null were not run. Full metrics and seeds: `artifacts/compact/plan02/h2_verified_v2_publication2/`; main figure: `figures/fig_plan02_main.pdf` and `.png`.

Publication provenance limitation: the original run binding was preserved. The publication copy uses a new binding because the current `plan02_bridge.py` hash differs from the original binding; the migrated snapshot does not contain the old source bytes for a direct code diff. `plan02_bridge.py` is outside the Plan02 fit/scoring call path. No clustering fits were repeated for publication. `publication_accounting_audit.json` records the binding hashes and per-artifact counts. The 323 NPZ payloads comprise 14 PCA comparison fit payloads, 308 real/null clustering payloads, and one PCA basis artifact (`H2_pca.npz`); the latter is not a clustering fit. `fit_accounting.json` counts 322 new clustering fits; PCA comparison fits are separately listed in `batch_budget.json`.

## 28. Plan03A — production preflight and pilot

H2 W0 native; train144346, validation30931, metric sample5000. Two production grid fits completed: K-means k2 seed42 (fit0.314s) and GMM full k2 seed42 (fit3.387s). Both converged; frozen-pipeline train/validation predictions replayed exactly. Remaining grid:33 fits (6 K-means,27 GMM). No test access. Artifacts: `artifacts/single/plan03a/run/`; preflight: `docs/plan03/PLAN03_PREFLIGHT_REPORT.md`. Full regression checkpoint:277 passed in30.66s; Ruff passed.

## 29. Plan03 — So sánh mô hình trên H2 và shortlist cho Plan04

Input: `artifacts/single/plan03a/bound/upstream.json`; execution manifest: `artifacts/single/plan03a/run/plan03_execution_manifest.json`. Representation: native H2 W0, ordered9; train 144,346; validation 30,931; fixed Silhouette sample 5,000 IDs. Preprocessing: frozen train StandardScaler; log1p on `mean_basket`, `basket_iqr`, `expected_distinct_3_orders`; no PCA. Test access: false.

The 35 manifest jobs completed: two pilot checkpoints were reused (K-means k=2 and GMM full k=2), and 33 fits were new (6 K-means and 27 GMM). All completed and converged; the grid records no warnings. Internal `n_init` is included in each fit configuration and is not counted as additional grid jobs.

| Selected candidate | Validation sizes | H2 Silhouette | H2 DB | History η² | Other recorded metrics |
|---|---:|---:|---:|---:|---|
| K-means k=2 | 10,810 (34.95%); 20,121 (65.05%) | 0.20627 | 1.87660 | 0.02089 | Train inertia 1,050,366.35; fit 0.314 s; predict 0.003 s; score 0.747 s |
| GMM tied k=2 | 27,279 (88.19%); 3,652 (11.81%) | 0.27176 | 1.70565 | 0.02278 | Train AIC 2,859,031; BIC 2,859,663; validation log likelihood −9.89408; fit 2.908 s; predict 0.027 s; score 0.532 s |

Shortlist được ghi trong `plan04_model_shortlist.json`: K-means k=2 và GMM tied k=2, mỗi họ một cấu hình. Selection protocol: eligibility, Pareto và tie-breaking đã khóa trước batch.

Validation silhouette diagnostics for selected candidates: K-means negative share 8.48% trên toàn sample (24.58% trong cụm 0; 0% trong cụm 1); GMM tied negative share 4.41% in cluster 0 and 17.18% in cluster 1. GMM posterior maximum probability mean 0.9674 (median 0.9996); mean posterior entropy 0.1158. GMM covariance diagnostics, posterior summaries, conditional history profiles, raw-unit feature discrimination, nearest-other-cluster overlap, and validation labels are in `artifacts/single/plan03a/run/`. The full grid is `algorithm_grid.parquet`; selected Plan04 input is `plan04_model_shortlist.json`.

Profiling sử dụng các biến đầu vào phân cụm. Chưa thực hiện external business validation, Plan04 hoặc đánh giá test. Phần thảo luận và quyết định nghiên cứu nằm trong `report_new.md`.

## 30. Plan04A — preflight và history cache

Validation C20:7608 khách; prefix5/10/20/full cùng IDs. Raw-data verification:20 khách,seed4200,9 features; full-history equivalence rtol1e-10,atol1e-10. Cache runtime:86.67s. Reuse K-means k2 seeds43/44:2 checkpoints; seed42 hai candidates từ Plan03. Clustering fit mới trong Plan04A:0; remaining12. Artifacts: `artifacts/single/plan04a/`. No test access.

## 31. Plan04B — stability of the two H2 candidates

Protocol binding: `artifacts/single/plan04a/run/plan04_execution_manifest.json`; upstream H2 train/validation binding and H2 prefix-cache hashes were verified by the non-approve command. Native H2 W0 ordered9; official train-frozen scaler; three `log1p` columns; train 144,346, validation 30,931; test access false. Initialization seeds 42/43/44. Five shared 80% train resamples, seeds 4100–4104; preprocessing refit within each resample and quality scored in the fixed H2 reference. History comparison used the common 7,608-user C20 validation cohort at prefixes 5/10/20/full; full history is a reference, not ground truth.

| Candidate | Init ARI, median [min–max] | Resample ARI, median [min–max] | Resample min matched Jaccard, min | Validation cluster sizes at seed42 |
|---|---:|---:|---:|---:|
| K-means k=2 | 0.99570 [0.99414–0.99687] | 0.98972 [0.98170–0.99831] | 0.98703 | 10,810 / 20,121 |
| GMM tied k=2 | 0.99980 [0.99941–1.00000] | 0.99511 [0.99296–0.99608] | 0.99020 | 27,279 / 3,652 |

Initialization seed-pair ARI/NMI/minimum matched Jaccard: K-means 42–43 0.99570/0.98829/0.99695; 42–44 0.99414/0.98348/0.99584; 43–44 0.99687/0.99037/0.99778. GMM 42–43 0.99980/0.99909/0.99973; 42–44 0.99941/0.99757/0.99918; 43–44 1.00000/1.00000/1.00000. Resample median NMI: K-means 0.97539; GMM 0.98385. All initialization/resampling partitions had 2 observed clusters, converged, with no recorded warnings or invalid outputs.

For history profiles against full labels, exact agreement/switch rate at prefix 5 were 83.36%/16.64% for K-means and 89.88%/10.12% for GMM; at prefix 10: 89.21%/10.79% and 93.45%/6.55%; at prefix 20: 94.14%/5.86% and 96.95%/3.05%. Against prefix20, prefix5 ARI was 0.51491 (K-means) and 0.51088 (GMM); prefix10 ARI was 0.71038 and 0.69081. Invalid fractions were zero. GMM posterior mean L1 shift versus full was 0.20928 at prefix5, 0.13811 at prefix10, and 0.06428 at prefix20. Per-cluster retention and Jaccard are in `history_transitions.csv`.

Remaining fits: 12 new (2 GMM initialization plus 10 resampling); 2 K-means initialization checkpoints reused, plus seed42 reference estimators for both candidates; history fitting: 0. Initialization/resampling completed. Total recorded fit time: K-means 2.04 s; GMM tied 23.17 s. Preflight RSS was 742,196 KiB; execution `resource_log.csv` records fit/predict/score durations but not sampled peak RSS. Final state: Plan04 manifest `complete`; Plan05 finalist shortlist đã được chủ dự án duyệt: `complete`, `approved=true`, đúng hai candidates. No final model was locked; Plan05 not run.

Outputs: `artifacts/single/plan04a/run/` including `initialization_stability.csv`, `pairwise_stability.csv`, `resampling_stability.csv`, `history_stability.csv`, `history_transitions.csv`, `resample_ids.parquet`, `resource_log.csv`, `plan04_manifest.json`, `summary.md`, and `plan05_finalist_shortlist.json`. Full per-run rows and converted checkpoints are retained. Stability evidence is specific to the tested seeds, five resamples, and C20 history cohort; it is not external future validation.

<!-- plan04-history-review:start -->
### 31.1. History stability trên cùng cohort C20

Cohort gồm 7.608 khách validation ở cả bốn views. Full history là reference, không phải ground truth. Nhãn cụm được giữ nguyên từ frozen seed42 estimator; không Hungarian-relabel giữa các prefix. Retention = overlap/n_full; Jaccard = overlap/(n_full+n_prefix−overlap).

| Model | Prefix → full | ARI | NMI | Agreement (%) | Switch (%) |
|---|---|---:|---:|---:|---:|
| K-means | 5 | 0.43683 | 0.35368 | 83.36 | 16.64 |
| K-means | 10 | 0.60300 | 0.47755 | 89.21 | 10.79 |
| K-means | 20 | 0.76973 | 0.64600 | 94.14 | 5.86 |
| GMM tied | 5 | 0.38610 | 0.25480 | 89.88 | 10.12 |
| GMM tied | 10 | 0.53405 | 0.38607 | 93.45 | 6.55 |
| GMM tied | 20 | 0.73453 | 0.58302 | 96.95 | 3.05 |

| Model | View | Cluster0 n (%) | Cluster1 n (%) |
|---|---|---:|---:|
| K-means | 5 | 2851 (37.47) | 4757 (62.53) |
| K-means | 10 | 2442 (32.10) | 5166 (67.90) |
| K-means | 20 | 2205 (28.98) | 5403 (71.02) |
| K-means | full | 1965 (25.83) | 5643 (74.17) |
| GMM tied | 5 | 6537 (85.92) | 1071 (14.08) |
| GMM tied | 10 | 6755 (88.79) | 853 (11.21) |
| GMM tied | 20 | 6993 (91.92) | 615 (8.08) |
| GMM tied | full | 7183 (94.41) | 425 (5.59) |

| Model | Prefix | Cluster(full) | Retention (%) | Jaccard |
|---|---:|---:|---:|---:|
| K-means | 5 | 0 | 90.33 | 0.58369 |
| K-means | 5 | 1 | 80.93 | 0.78296 |
| K-means | 10 | 0 | 91.25 | 0.68592 |
| K-means | 10 | 1 | 88.50 | 0.85881 |
| K-means | 20 | 0 | 94.76 | 0.80676 |
| K-means | 20 | 1 | 93.92 | 0.92238 |
| GMM tied | 5 | 0 | 90.14 | 0.89372 |
| GMM tied | 5 | 1 | 85.41 | 0.32039 |
| GMM tied | 10 | 0 | 93.55 | 0.93101 |
| GMM tied | 10 | 1 | 91.76 | 0.43919 |
| GMM tied | 20 | 0 | 97.06 | 0.96780 |
| GMM tied | 20 | 1 | 95.06 | 0.63522 |

### 31.2. Transition matrices (counts)

Hàng là nhãn full history (0,1); cột là nhãn prefix (0,1). Mỗi ma trận có tổng 7.608. Tỷ lệ theo hàng nằm trong `history_transitions.csv`.

| Model | Prefix | Full0 → prefix0 / prefix1 | Full1 → prefix0 / prefix1 |
|---|---:|---:|---:|
| K-means | 5 | 1775 / 190 | 1076 / 4567 |
| K-means | 10 | 1793 / 172 | 649 / 4994 |
| K-means | 20 | 1862 / 103 | 343 / 5300 |
| GMM tied | 5 | 6475 / 708 | 62 / 363 |
| GMM tied | 10 | 6720 / 463 | 35 / 390 |
| GMM tied | 20 | 6972 / 211 | 21 / 404 |

Nguồn: `artifacts/single/plan04a/run/history_stability.csv`, `history_transitions.csv`, `history_predictions.parquet`. Không fit/predict thêm hoặc sử dụng test trong bước tổng hợp này.
<!-- plan04-history-review:end -->

## 30. Plan05 validation gate — blocked before scoring

Plan05 chưa prediction/scoring. Kiểm tra research split: cả30.931 IDs là validation;
research-test overlap0. `eval_set=test` gốc mô tả final basket không được công bố,
không phải nhãn research split. Không đọc test basket/outcome. Kết luận vi phạm
no-test ở entry trước được đính chính; resolution:
`artifacts/single/plan05/validation_source_resolution/resolution.json`.
Partial inputs cũ giữ audit-only; production inputs cần được tạo và xác minh riêng.

## 32. Plan05 business validation — authorized research validation

This section supersedes the historical blocked status in section30. The
source-resolution record identifies 30,931 research-validation IDs and zero
research-test overlap. All 30,931 users were profiled using the frozen H2 W0
ordered9 representation and official train-fitted preprocessing. Outcome analysis
used only the 19,637 users with an observed released `eval_set=train` final basket;
11,294 users whose Instacart `eval_set` was `test` had no released basket and were
excluded from outcome-specific summaries and not imputed. All models used the same
eligible IDs. The scoped joins record zero duplicate product lines within baskets,
zero reordered-flag mismatches, and zero missing observed train baskets. No test
features, predictions, or outcomes were accessed.

Finalist checkpoints were loaded from Plan03; no clustering or preprocessing fits
were run. Each finalist scored its native frozen H2 space. The upstream binding
contains no separate historical R0/R1 matrices; H2 was not labelled or recomputed
as R0. Silhouette and Davies–Bouldin use the fixed 5,000-user metric sample;
history η² uses all 30,931 validation users.

| Candidate | Outcome eligible n (cluster 0 / 1) | Native H2 Silhouette / DB / history η² | Cluster 0 − 1 next basket, products [95% CI] | Reorder rate, percentage points [95% CI] | Next new products [95% CI] | Next gap, days [95% CI] |
|---|---:|---|---|---|---|---|
| K-means k=2 | 6,849 / 12,788 | 0.20627 / 1.87660 / 0.02089 | −7.719 [−7.889, −7.538] | −1.49 [−2.38, −0.55] | −2.551 [−2.658, −2.444] | 1.935 [1.625, 2.243] |
| GMM tied k=2 | 17,312 / 2,325 | 0.27176 / 1.70565 / 0.02278 | 7.250 [7.056, 7.441] | −6.52 [−7.97, −5.24] | 2.878 [2.740, 3.029] | −3.037 [−3.472, −2.544] |

Intervals are paired-user percentile bootstrap 95% intervals (500 resamples, seed
5100). The table reports cluster mean contrasts, not causal effects. Conditional
cluster contrasts and support by prior-order cohort are in
`artifacts/single/plan05/h2_business_validation_v2/validation_final/future_pairwise.csv`
and `future_conditional.csv`. Figure: [GMM tied future outcomes by prior-order
cohort](figures/fig_plan05_future_by_history.pdf) ([PNG preview](figures/fig_plan05_future_by_history.png)); point estimates and paired-user bootstrap intervals are shown for each cohort.

Next-gap measurements are recorded `days_since_prior_order` values capped at30;
they do not represent uncensored elapsed time. The 51–99-order GMM minority
contrast has 46 eligible users and its next-gap interval includes zero. Validation
is used for model selection; future-outcome evidence applies only to the observed
basket subset. No final lock or test evaluation was performed.

Outputs: `artifacts/single/plan05/h2_business_validation_v2/experiment.json`,
`inputs/scoped_validation/`, and `validation_final/` (manifest, profiles, future
outcomes, conditional comparisons, eligibility, resource log, checkpoints and
model-specific profile figures; `validation_model_recommendation.json` and
`pending_final_lock_record.json`). Full tables and execution manifest are in the
artifact directory. Implementation tests: all 65 Plan05 tests passed; Ruff passed.

## 33. Final held-out test — GMM tied k=2, native H2 W0

Final model: official Plan03 seed42 checkpoint, ordered9 H2, three locked log1p
transforms, train-fitted StandardScaler, W0, no PCA clustering. Owner approval
và hai enforced gates: `artifacts/single/final_stage_v1/final_model_source_lock.json`
trước test preparation; `final_model_lock.json` theo official create_final_lock trước
prediction/scoring. Metadata-only validation binding nằm trong validation_binding;
validation gốc và artifacts Plan01–05 không đổi. Source lock chứa model/preprocessing,
raw-source/split/checkpoint/code hashes; evaluation lock chứa materialized test specification.

Research test n=30.932, không giao train144.346/validation30.931. Feature extraction
chỉ dùng prior; test inference không fit model/scaler. Distance sample n=5.000,
seed5400; history η² và posterior trên toàn test. Bootstrap customer-level500 lần,
seed5100; contrast cluster0−cluster1, percentile95% CI, cùng outcome/cohort definitions
như validation. Không impute outcomes. Dataset version được định danh bằng source SHA256
trong source lock, không dùng tên dataset làm định danh thay checksum.

| Chỉ số | Validation | Test |
|---|---:|---:|
| H2 Silhouette (sample5000) | 0,27176 | 0,26689 |
| Davies–Bouldin (sample5000) | 1,70565 | 1,64040 |
| History η² log1p(n_orders), full population | 0,02278 | 0,02555 |
| Cluster0 / cluster1 n | 27.279 / 3.652 | 27.256 / 3.676 |
| Cluster1 share (%) | 11,81 | 11,88 |
| Negative Silhouette (%) | 5,90 | 6,58 |
| Mean maximum posterior, full population | 0,96743 | 0,96630 |
| Mean normalized entropy, full population | 0,11579 | 0,11858 |

Test observed final baskets:19.610 (17.271/2.339 theo cluster0/1), coverage63,40%;
unobserved11.322, không impute. Coverage cluster0/1:63,37%/63,63%. Original Instacart
eval_set=test là trạng thái basket không công bố, không đồng nhất research-test split.
Basket/join audit: không missing observed basket, reordered mismatch0; nguồn và eligible
IDs ghi trong test_results/future_cohort_manifest.json. Gap bị cap30 ngày.

| Outcome (cluster0 − cluster1) | Validation [95% CI] | Test [95% CI] |
|---|---:|---:|
| Basket size (sản phẩm) | 7.250 [7.056; 7.441] | 7.267 [7.063; 7.448] |
| Reorder rate (điểm phần trăm) | -6.519 [-7.967; -5.239] | -8.599 [-10.178; -6.944] |
| Sản phẩm mới (sản phẩm) | 2.878 [2.740; 3.029] | 3.007 [2.871; 3.130] |
| Gap ghi nhận (ngày) | -3.037 [-3.472; -2.544] | -3.223 [-3.668; -2.795] |

Conditional test cohorts3–5/6–10/11–20/21–50/51–99: cluster0−1 basket differences
6,50–8,75 sản phẩm; reorder−15,11 đến−11,22 điểm phần trăm; new products1,66–4,12.
Các CI của ba outcome này không chứa0 ở năm cohorts. Next-gap CI chứa0 tại11–20,
21–50 và51–99; minority cell51–99 n=35. Full support và bootstrap details:
`test_results/future_pairwise.csv`, `future_conditional.csv`.

Test raw-profile median [Q1;Q3]: mean_basket cluster0=9,667 [6,680;13,600],
cluster1=2,917 [2,000;4,333]; expected_distinct_3_orders24,026 [16,920;33,139]
và6,192 [4,400;8,600]; basket_jaccard_mean0,139 [0,082;0,214]
và0,292 [0,167;0,448]. Đây là raw-unit profiling trên input features.

Cluster mapping cố định từ validation:0=Variety-oriented Shoppers,1=Routine-oriented
Shoppers. Predictions có customer_id, raw H2,n_orders, cluster_id, posterior0/1,
max posterior và normalized entropy trong test_predictions.parquet. Không đổi model,
hyperparameters hoặc thresholds sau test. New clustering fits0; scaler refits0;
PCA visualization reuse từ Plan02 train, không fit PCA trên test.

Comparison artifacts: *_validation_vs_test.csv trong final_stage_v1; posterior test
trong model output/posterior_diagnostics.csv. Bundle QA:100 validation users prediction
và posterior equivalence,3 users raw-history feature equivalence; PCA train geometry/hash
verified. Visualization sample2.000 validation users,1.000/cluster,seeds6100/6101,
không dùng tỷ trọng mẫu hiển thị thay population. Bundle và demo handoff không chứa UI.

---

## 34. So sánh Apriori và FP-Growth

Dữ liệu: mẫu ngẫu nhiên 10.000; 25.000; 50.000; 100.000; 200.000 đơn `prior` (seed 42), giữ 1.000 sản phẩm có số đơn cao nhất trên toàn bộ `prior`, `max_len = 3`, mlxtend 0.25.0. Mỗi lần chạy nằm trong một tiến trình riêng, giới hạn bộ nhớ ảo cấp thêm 3.000 MB (`RLIMIT_AS`) và thời gian 300 giây. Thời gian chỉ tính bước tìm tập phổ biến. RAM là mức tăng thêm trong lúc khai phá (VmHWM trừ VmRSS lúc bắt đầu, sau khi tiến trình con trả heap chưa dùng về hệ điều hành bằng `malloc_trim`). Khi Apriori vượt giới hạn ở một ngưỡng, các mẫu lớn hơn cùng ngưỡng không chạy Apriori.

| Số đơn | min_support | Tập phổ biến (1 / 2 / 3 món) | FP-Growth: giây | FP-Growth: MB | Apriori: giây | Apriori: MB | Cùng tập phổ biến |
| ---: | ---: | --- | ---: | ---: | ---: | ---: | --- |
| 10.000 | 1% | 118 (103 / 15 / 0) | 0,17 | 19,3 | 0,42 | 162,4 | Có |
| 10.000 | 0,5% | 360 (266 / 94 / 0) | 0,28 | 22,6 | 2,91 | 1.044,5 | Có |
| 10.000 | 0,2% | 1.553 (854 / 665 / 34) | 0,30 | 29,2 | vượt giới hạn | — | — |
| 25.000 | 1% | 117 (102 / 15 / 0) | 0,35 | 38,2 | 0,94 | 394,4 | Có |
| 25.000 | 0,5% | 336 (257 / 79 / 0) | 0,43 | 46,0 | 6,98 | 2.389,5 | Có |
| 25.000 | 0,2% | 1.463 (838 / 597 / 28) | 0,80 | 61,3 | không chạy | — | — |
| 50.000 | 1% | 116 (102 / 14 / 0) | 0,55 | 57,2 | 1,67 | 784,8 | Có |
| 50.000 | 0,5% | 333 (254 / 79 / 0) | 1,06 | 57,2 | vượt giới hạn | — | — |
| 50.000 | 0,2% | 1.419 (843 / 557 / 19) | 1,68 | 67,1 | không chạy | — | — |
| 100.000 | 1% | 117 (102 / 15 / 0) | 1,25 | 111,5 | 4,50 | 1.524,4 | Có |
| 100.000 | 0,5% | 330 (256 / 74 / 0) | 2,67 | 111,5 | không chạy | — | — |
| 100.000 | 0,2% | 1.428 (832 / 575 / 21) | 3,82 | 126,7 | không chạy | — | — |
| 200.000 | 1% | 117 (102 / 15 / 0) | 2,63 | 220,1 | vượt giới hạn | — | — |
| 200.000 | 0,5% | 326 (253 / 73 / 0) | 3,67 | 220,1 | không chạy | — | — |
| 200.000 | 0,2% | 1.423 (834 / 567 / 22) | 6,73 | 241,9 | không chạy | — | — |

- 6 / 6 lần cả hai thuật toán cùng chạy xong cho cùng tập phổ biến và cùng support (so đến 9 chữ số thập phân).
- Apriori vượt giới hạn bộ nhớ ảo 3.000 MB tại: 10.000 đơn với min_support 0,2%; 50.000 đơn với 0,5%; 200.000 đơn với 1%.
- Thời gian Apriori / FP-Growth ở các lần cùng chạy xong: 2,5 – 3,6 lần với min_support 1%; 10,6 – 16,3 lần với 0,5%.
- RAM Apriori / FP-Growth ở các lần cùng chạy xong: 8,4 – 13,7 lần với min_support 1%; 46,2 – 51,9 lần với 0,5%.
- FP-Growth chạy xong cả 15 cấu hình; lâu nhất 6,73 giây và 241,9 MB (200.000 đơn, min_support 0,2%).

![So sánh Apriori và FP-Growth](figures/fig_rules_benchmark.png)

*Hình 40. A: thời gian tìm tập phổ biến (giây, thang log) theo số đơn (thang log). B: RAM tăng thêm trong lúc khai phá (MB, thang log); dấu x: lần chạy Apriori dừng do vượt giới hạn bộ nhớ ảo cấp thêm 3.000 MB, đặt tại đường nét đứt (không phải giá trị đo). Màu: thuật toán; ký hiệu: min_support. Dữ liệu: mẫu đơn `prior` (seed 42), top-1.000 sản phẩm, `max_len = 3`.*

---

## 35. Bộ luật kết hợp trên toàn bộ đơn `prior`

Lệnh: `.venv/bin/python src/mine_rules.py --out v1` (không lấy mẫu). Tham số từ `config/project.toml`: FP-Growth, `min_support = 0,001`, `min_confidence = 0,10`, `max_len = 3`, top 1.000 sản phẩm theo số đơn trên toàn bộ `prior`, seed 42, mlxtend 0.25.0. Luật được giữ khi vế phải gồm 1 sản phẩm và lift > 1. Thời điểm chạy: 2026-11-27 01:19 GMT+07:00. Nguồn số liệu: `artifacts/association/v1/run_config.json`, `rules.csv`, `products_top.csv`.

| Chỉ số | Giá trị |
| --- | ---: |
| Số giao dịch (đơn `prior`) | 3.214.874 |
| Dòng đơn–sản phẩm của các đơn | 32.434.489 |
| Dòng giữ lại sau khi lọc top 1.000 sản phẩm | 17.515.025 |
| Số đơn của sản phẩm xếp hạng 1.000 | 5.445 |
| Tập phổ biến (1 / 2 / 3 món) | 3.109 (1.000 / 1.883 / 226) |
| Số luật | 1.789 |
| Luật có vế trái 1 / 2 sản phẩm | 1.243 / 546 |
| Số sản phẩm khác nhau xuất hiện trong luật | 311 |
| Số sản phẩm khác nhau ở vế phải | 68 |
| Giỏ đánh giá (đơn `train`, chia theo `user_id`, seed 42): validation / test | 65.604 / 65.605 |
| Thời gian đọc / chuẩn bị / khai phá / sinh luật (giây) | 11,11 / 3,81 / 130,45 / 0,58 |

---

## 36. Đánh giá gợi ý mua kèm

Luật kết hợp và thứ tự phổ biến lấy từ artifact `association/v1` (mục 35: toàn bộ 3.214.874 đơn `prior`, top 1.000 sản phẩm, 1.789 luật). Hai tập đánh giá lấy từ các đơn Instacart `train` và tách theo `user_id`. Các giỏ có ít nhất hai sản phẩm khác nhau được giữ lại. Mỗi giỏ được ẩn một sản phẩm bằng seed 42 và mã đơn. Các phương án dùng cùng giỏ đã ẩn trong mỗi tập, với tối đa 5 gợi ý trên mỗi giỏ. Phương án chọn trên validation theo Hit@5; test chấm phương án đã chọn và độ phổ biến.

| Tập | Giỏ đánh giá | Món ẩn thuộc catalog top 1.000 |
|---|---:|---:|
| Validation | 62.121 | 32.014 (51,53%) |
| Test | 62.243 | 31.888 (51,23%) |

| Tập | Phương án | Hit@5 (%) | Precision@5 (%) | MRR@5 (0–1) | Độ phủ giỏ (%) |
|---|---|---:|---:|---:|---:|
| Validation | Confidence-first | 5,5263 | 1,1053 | 0,031961 | 80,0534 |
| Validation | Lift-first | 4,5798 | 0,9160 | 0,023842 | 80,0534 |
| Validation | Độ phổ biến | 5,1013 | 1,0203 | 0,027799 | 100,0000 |
| Test | Confidence-first | 5,3837 | 1,0767 | 0,031393 | 80,1423 |
| Test | Độ phổ biến | 4,9628 | 0,9926 | 0,027148 | 100,0000 |

Hit@5 là tỷ lệ giỏ có món ẩn trong tối đa 5 gợi ý. Precision@5 là số lần
tìm đúng chia cho 5 lần số giỏ, kể cả khi một giỏ nhận ít hơn 5 gợi ý.
MRR@5 là trung bình nghịch đảo thứ hạng món ẩn, với giá trị 0 nếu trượt.
Độ phủ giỏ là tỷ lệ giỏ nhận ít nhất một gợi ý. Phương án lưu từ validation
theo Hit@5 là confidence-first. Trên test, chênh lệch Hit@5 giữa
confidence-first và độ phổ biến là 0,4209 điểm phần trăm.

Nguồn số liệu lưu trong `artifacts/association/v1/recommendation/validation.json`
và `artifacts/association/v1/recommendation/test.json`.
