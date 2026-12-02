# Execution Log

Nhật ký này liên kết từng lần chạy với số liệu, bảng hoặc figure được ghi trong
`docs/report.md`. Dùng timezone `GMT+07:00` và thêm entry theo thứ tự thời gian tăng dần.

## Entry template

```markdown
## YYYY-MM-DD HH:MM GMT+07:00 — <step name>

- Report updated: `<section or table/figure reference>`
- Command/script: `<exact command or script path>`
- Input/source: `<data and source paths>`
- Parameters/seed: `<parameters and random seed>`
- Output: `<generated file paths>`
- Recorded values: `<only the values copied into report.md>`
```

## 2026-10-20 21:47 GMT+07:00 — Visualize customer behavior EDA

- Report updated: `docs/report.md` mục 3–8 và Figure 3–7 (thêm mục 4 ngày/giờ đặt hàng, mục 5 khoảng cách giữa các đơn, mục 6 kích thước giỏ, mục 7 biến động kích thước giỏ; cập nhật bảng file sinh ra)
- Command/script: `.venv/bin/python src/eda_behavior.py`; `.venv/bin/python src/figures_paper.py`
- Input/source: `data/orders.csv`, `data/orders_prior.csv`, `data/order_products__prior.csv`
- Parameters/seed: seed 42 (không lấy mẫu ngẫu nhiên, dùng toàn bộ dữ liệu); đọc `order_products__prior.csv` theo chunk 5.000.000 dòng; loại 206.209 đơn đầu tiên (NaN) khỏi phân phối khoảng cách; biến động giỏ tính trên các cặp đơn liên tiếp trong `prior`
- Output: `docs/figures/fig_orders_per_customer.pdf`/`.png`, `fig_order_timing.pdf`/`.png`, `fig_days_since_prior.pdf`/`.png`, `fig_basket_size.pdf`/`.png`, `fig_basket_variation.pdf`/`.png`, `docs/behavior_summary.json`
- Recorded values: 206.209 khách, 3.421.083 đơn, median 10 đơn/khách, Q3 20; thời điểm đặt hàng n = 3.214.874, ngày mã 0 cao nhất 17.35%, giờ 10 cao nhất 8.46%, khung 9–16 giờ 64.96%; khoảng cách n = 3.008.665, median 7 ngày, 0 ngày 64.436 (2.14%), 30 ngày 10.18%; giỏ hàng n = 3.214.874, mean 10.09 item, median 8, Q3 14, max 145; biến động n = 3.008.665 cặp, median |Δ| = 3, không đổi 10.68%, r lag-1 = 0.5783
- Note: Figure 1–2 được vẽ lại theo cùng palette/font sans-serif; số liệu không đổi.

## 2026-10-20 22:26 GMT+07:00 — Visualize product popularity, diversity and reorder behavior

- Report updated: `docs/report.md` thêm mục 8–12 và Figure 8–13; đổi mục "File sinh ra" thành mục 13
- Command/script: `.venv/bin/python src/eda_products.py`
- Input/source: `data/order_products__prior.csv`, `data/orders_prior.csv`, `data/products.csv`, `data/aisles.csv`, `data/departments.csv`
- Parameters/seed: seed 42 (không lấy mẫu ngẫu nhiên); đọc theo chunk 4.000.000 dòng; loại 2.078.068 dòng thuộc đơn đầu tiên khi tính reorder; ngưỡng hiển thị: sản phẩm ≥ 100 dòng hợp lệ cho phân phối, ≥ 5.000 cho top tỉ lệ, aisle ≥ 10.000
- Output: `docs/figures/fig_top_products.pdf`/`.png`, `fig_top_groups.pdf`/`.png`, `fig_popularity_longtail.pdf`/`.png`, `fig_customer_diversity.pdf`/`.png`, `fig_reorder_products.pdf`/`.png`, `fig_reorder_groups.pdf`/`.png`, `docs/product_summary.json`
- Recorded values: 49.677 sản phẩm, 32.434.489 dòng; Banana 472.565 dòng (1.46%); produce 29.23%, dairy eggs 16.69%; Gini 0.8738, top 1% = 42.80%, top 10% = 81.43%, 4.538 sản phẩm cho 80%; diversity median 48 (Q1 25, Q3 86, max 726), median 4.77 sản phẩm/đơn; reorder 63.01% trên 30.356.421 dòng hợp lệ, median sản phẩm 53.85%, dairy eggs 71.39%, milk aisle 82.82%
- Tests: `tests/test_eda_products.py` (3 test cho Gini/long-tail, tổng hợp nhóm và tỉ lệ sản phẩm); `python -m pytest` 7 passed
- Note: `reordered` của đơn đầu tiên bằng 0 cho toàn bộ 2.078.068 dòng, nên các đơn này được loại khỏi mẫu số tỉ lệ mua lại.

## 2026-10-20 22:28 GMT+07:00 — Correct diversity order groups and section numbering

- Report updated: `docs/report.md` mục 11 (bảng độ đa dạng theo nhóm số đơn), đánh số lại mục 8–13; `docs/product_summary.json` cập nhật `diversity.by_order_group`
- Command/script: `.venv/bin/python src/eda_products.py`; `.venv/bin/python -m pytest`
- Input/source: `data/order_products__prior.csv`, `data/orders_prior.csv`, `data/products.csv`
- Parameters/seed: seed 42; nhóm theo tổng số đơn = số đơn `prior` + 1; bins (3, 10], (10, 25], (25, 50], (50, 100]
- Output: `docs/product_summary.json`; các figure 8–13 được tái tạo cùng lần chạy
- Recorded values: sửa tỉ lệ mua lại của Organic Blueberries từ 67.73% thành 67.69%; nhóm 4–10 đơn: 104.513 khách, median 30 sản phẩm, 6.00 sản phẩm/đơn prior; 11–25: 63.671, 67, 4.54; 26–50: 27.115, 112, 3.35; 51–100: 10.910, 162, 2.41; tổng 206.209 khách
- Tests: `tests/test_eda_products.py` thêm 3 test; `python -m pytest` 7 passed
- Note: bảng trước đó dùng trực tiếp số đơn `prior` với bin bắt đầu tại 3 nên bỏ sót 23.986 khách có 3 đơn `prior` (4 đơn tổng); đã sửa bằng cách dùng tổng số đơn.

## 2026-10-20 23:02 GMT+07:00 — Visualize purchase frequency, recency and product co-occurrence

- Report updated: `docs/report.md` thêm mục 13–15 và Figure 14–16; đổi mục "File sinh ra" thành mục 16
- Command/script: `.venv/bin/python src/eda_repeat.py`; `.venv/bin/python src/eda_cooccurrence.py`
- Input/source: `data/orders_prior.csv`, `data/orders_train.csv`, `data/order_products__prior.csv`, `data/order_products__train.csv`, `data/products.csv`
- Parameters/seed: seed 42 (không lấy mẫu ngẫu nhiên); holdout là đơn `train` ngay sau `prior`; 131.209 khách train; recency tính bằng số đơn, không dùng ngày vì `days_since_prior_order` cap 30; co-occurrence giới hạn 300 sản phẩm phổ biến nhất, support ≥ 0,05% cho bảng lift, mỗi sản phẩm tối đa 1 cặp và mỗi aisle tối đa 3 cặp khi chọn top lift
- Output: `docs/figures/fig_purchase_frequency_repurchase.pdf`/`.png`, `fig_recency_repurchase.pdf`/`.png`, `fig_product_pairs.pdf`/`.png`, `docs/repeat_summary.json`, `docs/cooccurrence_summary.json`
- Recorded values: 8.474.661 cặp; 20.641.991 dòng prior; 828.824/1.384.617 dòng train là mua lại (59,86%), 6,32 sản phẩm mua lại/đơn; xác suất mua lại theo cặp 9,78%; tần suất 1 lần 59,98%, ≥2 lần 40,02%; mua lại theo tần suất 4,71% → 48,43%; recency median 4 đơn, 16,04% recency 0; mua lại theo recency 27,92% → 1,05%; 3.214.874 đơn, 44.850 cặp trong 300 sản phẩm, 4.677 cặp support ≥ 0,05%; cặp cùng đơn nhiều nhất 62.341 đơn (1,94%), lift cao nhất 73,64
- Tests: `tests/test_eda_repeat.py` (2 test) và `tests/test_eda_cooccurrence.py` (2 test); `python -m pytest` 11 passed
- Dependency: thêm `scipy` vào `requirements.txt` cho ma trận thưa co-occurrence
- Note: mẫu mua lại chỉ gồm khách có đơn `train`; xác suất 9,78% là trên cặp (khách, sản phẩm), không phải tỉ lệ dòng trong đơn.

## 2026-10-21 08:08 GMT+07:00 — Redesign Figures 1–3

- Report updated: `docs/report.md` mục 1–3 (caption Figure 1–3)
- Command/script: `.venv/bin/python src/figures_paper.py`; `.venv/bin/python -` (gọi `eda_behavior.fig_orders_per_customer` với `docs/behavior_summary.json`); `.venv/bin/python -m ruff check src tests`; `.venv/bin/python -m pytest -q`
- Input/source: `docs/summary.json`, `docs/behavior_summary.json`, `data/orders.csv`
- Parameters/seed: seed 42 (không lấy mẫu ngẫu nhiên); Figure 1–2 đọc lại số liệu từ `docs/summary.json`; Figure 3 đếm `user_id` trên `data/orders.csv`; không thay đổi dữ liệu nguồn
- Output: `docs/figures/fig_eval_split.pdf`/`.png`, `fig_missing.pdf`/`.png`, `fig_orders_per_customer.pdf`/`.png` (PNG 300 dpi, PDF vector)
- Recorded values: 3.421.083 đơn = prior 3.214.874 (93,97%) + train 131.209 (3,84%) + test 75.000 (2,19%); 23 cột trên 6 file, 1 cột có missing 6,03% (206.209 dòng); 206.209 khách, median 10 đơn, Q3 20 đơn, 1.374 khách ở mốc 100
- Tests: `python -m pytest` 11 passed; `ruff check src tests` passed
- Note: Figure 1 chuyển sang 2 panel (A: thanh 100% tỉ lệ, B: số đơn thang log) thay cho thanh log bị cắt trục; Figure 2 chuyển từ barh 23 dòng sang dot plot có nhóm theo file; Figure 3 bỏ histogram bin rộng 1 đứt quãng, tô riêng cột mốc 100 và vẽ ECDF dạng step.

## 2026-10-22 22:23 GMT+07:00 — Visualize table sizes, department popularity and first-in-cart products

- Report updated: `docs/report.md` mục 16–18 và Figure 17–19; thêm script/file vào mục 25 "File sinh ra"
- Command/script: `.venv/bin/python src/eda_catalog.py`
- Input/source: `data/orders.csv`, `data/order_products__prior.csv`, `data/order_products__train.csv`, `data/products.csv`, `data/aisles.csv`, `data/departments.csv`
- Parameters/seed: seed 42 (chỉ dùng để lấy 250 điểm thô mỗi department cho strip plot); đọc theo chunk 4.000.000 dòng; ngưỡng tỉ lệ vào giỏ đầu: sản phẩm ≥ 5.000 dòng; top 10% = làm tròn lên số sản phẩm của department
- Output: `docs/figures/fig_dataset_overview.pdf`/`.png`, `fig_department_popularity.pdf`/`.png`, `fig_first_in_cart.pdf`/`.png`, `docs/catalog_summary.json`
- Recorded values: orders.csv 3.421.083 dòng, order_products__prior 32.434.489, order_products__train 1.384.617, products 49.688, aisles 134, departments 21; 49.677 sản phẩm có dòng prior; produce median 329 dòng/sản phẩm, missing median 12; top 10% sản phẩm chiếm 81,23% dòng produce và 48,57% dòng pets; 3.214.874 dòng ở vị trí giỏ đầu; Banana 110.916 lần ở vị trí 1 (23,47%); Organic Low Fat Milk tỉ lệ cao nhất 40,51%
- Tests: `tests/test_eda_extra.py` (`top_share`); `python -m pytest` 16 passed
- Note: các giá trị trên lấy từ `docs/catalog_summary.json`; không sửa file trong `data/`.

## 2026-10-22 22:23 GMT+07:00 — Visualize basket size by time, customer profile, behavior groups and reorder rate

- Report updated: `docs/report.md` mục 19–22 và Figure 20–23; thêm script/file vào mục 25
- Command/script: `.venv/bin/python src/eda_customers.py`
- Input/source: `data/orders_prior.csv`, `data/order_products__prior.csv`
- Parameters/seed: seed 42 (chọn 6.000 khách cho scatter PCA); chunk 4.000.000 dòng; 4 đặc trưng PCA = mean_gap, mean_basket, distinct_products, reorder_rate; `log1p` cho mean_gap, mean_basket, distinct_products rồi z-score; nhóm = tertile của mean_gap (không clustering); PCA bằng SVD numpy trên toàn bộ 206.209 khách; reorder rate của khách tính trên dòng của đơn `order_number ≥ 2`; không có đơn thiếu item và không có khách thiếu giá trị
- Output: `docs/figures/fig_basket_by_time.pdf`/`.png`, `fig_customer_profile.pdf`/`.png`, `fig_customer_segments.pdf`/`.png`, `fig_reorder_rate.pdf`/`.png`, `docs/customer_summary.json`
- Recorded values: giỏ median 9 (mã 0 và 6, mean 11,13 và 10,74) và 8 các ngày còn lại; median số đơn prior 9, sản phẩm khác nhau 48, giỏ trung bình 8,93, tỉ lệ mua lại 50,00%; Spearman số đơn–đa dạng 0,6736; ba nhóm mean_gap có 68.746 / 68.874 / 68.589 khách; PC1 47,88%, PC2 30,39% phương sai; reorder 58,97% trên mọi dòng prior, 63,01% trên đơn `order_number ≥ 2`; tỉ lệ gộp theo order_number 27,24% (2) → 84,26% (99); theo ngày 73,88% (0), 61,76% (1), 45,56% (30)
- Tests: `tests/test_eda_extra.py` (`reorder_by`, `standardize`, `pca`, `frequency_groups`); `python -m pytest` 16 passed
- Note: số đơn prior mỗi khách trong mục 20 (min 3, max 99) khác Figure 3 (đếm cả đơn train/test, min 4, max 100). Mã `order_dow` 0 và 6 được ghi nguyên như trong dữ liệu.

## 2026-10-22 22:23 GMT+07:00 — Visualize department co-occurrence and support vs lift

- Report updated: `docs/report.md` mục 23–24 và Figure 24–25; thêm script/file vào mục 25
- Command/script: `.venv/bin/python src/eda_association.py`
- Input/source: `data/orders_prior.csv`, `data/order_products__prior.csv`, `data/products.csv`, `data/departments.csv`
- Parameters/seed: seed 42 (không lấy mẫu ngẫu nhiên); chunk 4.000.000 dòng; department hiện diện theo đơn (mỗi đơn tính một lần mỗi department); cặp sản phẩm giới hạn 300 sản phẩm phổ biến nhất, support ≥ 0,05%, top 50 theo số đơn chứa cả hai; Spearman không hiệu chỉnh multiple testing
- Output: `docs/figures/fig_department_pairs.pdf`/`.png`, `fig_support_vs_lift.pdf`/`.png`, `docs/association_summary.json`
- Recorded values: 210 cặp department, lift 0,11 – 3,10, 185 cặp lift > 1; produce + dairy eggs support 55,05% (1.769.735 đơn), lift 1,08; alcohol + other lift cao nhất 3,10; Spearman support–lift 0,5607 (44.850 cặp) và 0,0286 (4.677 cặp support ≥ 0,05%, p = 0,050); 15 cặp có số đơn cao nhất lift 1,44 – 3,00; 49/50 cặp top số đơn có lift > 1
- Tests: `tests/test_eda_extra.py` (`department_cooccurrence`, `support_lift`); `python -m pytest` 16 passed
- Note: ma trận đồng xuất hiện department dùng mảng bool theo đơn để tránh đếm đúp khi một đơn nằm ở hai chunk.

## 2026-10-26 09:17 GMT+07:00 — Verify commentary figures and remove bold from report text

- Report updated: `docs/report.md` mục 5, 6, 20 (số liệu trong phần Nhận xét); bỏ in đậm ở phần text và nhận xét mục 1–22 (giữ in đậm ở tiêu đề bảng và hàng tổng trong bảng)
- Command/script: inline `.venv/bin/python` (pandas) — not saved as script
- Input/source: `data/orders.csv`, `data/order_products__prior.csv`
- Parameters/seed: not applicable; kích thước giỏ = số dòng order–product mỗi đơn `prior`; tỉ lệ mua lại của khách tính trên dòng của đơn `order_number ≥ 2`
- Output: `docs/report.md`
- Recorded values: mode kích thước giỏ 5 item (228.330 đơn, 7,10%), 6 item (227.675 đơn, 7,08%); đơn ≥ 40 item 0,50%; đơn ≤ 8 item 51,39%, ≤ 14 item 77,82%; `days_since_prior_order` 7 ngày 10,18%, 14 ngày 3,09%, 21 ngày 1,37%, 28 ngày 0,79%, 30 ngày 10,18%; 11 sản phẩm trong catalog không xuất hiện trong `prior`; khách có tỉ lệ mua lại 0% là 1,48%, 100% là 0,47%; khách có giỏ trung bình 5–13 item là 56,15%
- Tests: not applicable
- Note: `.venv` được tạo mới và cài `requirements.txt`.

## 2026-10-26 09:40 GMT+07:00 — Add dataset overview section

- Report updated: `docs/report.md` mục 0 (Tổng quan về dataset) và danh sách mục ở đầu report
- Command/script: inline `.venv/bin/python` (pandas) kiểm tra schema, khoá và miền giá trị; `ls -la data/` cho dung lượng file — not saved as script
- Input/source: `data/orders.csv`, `data/order_products__prior.csv`, `data/order_products__train.csv`, `data/products.csv`, `data/aisles.csv`, `data/departments.csv`
- Parameters/seed: not applicable
- Output: `docs/report.md`, `docs/schema.dbml`
- Recorded values: số dòng 6 file (3.421.083 / 32.434.489 / 1.384.617 / 49.688 / 134 / 21); miền giá trị `order_number` 1–100, `order_dow` 0–6, `order_hour_of_day` 0–23, `days_since_prior_order` 0–30, `add_to_cart_order` 1–145 (prior) và 1–80 (train); 0 cặp `(order_id, product_id)` trùng trong `order_products__prior`; 0 cặp `(user_id, order_number)` trùng; mọi `order_id`/`product_id` trong `order_products__*` tồn tại trong `orders`/`products`; 206.209 khách, mỗi khách đúng 1 đơn `train` hoặc `test` (131.209 / 75.000)
- Tests: not applicable
- Note: thông tin nguồn (Kaggle 2017) và việc dữ liệu đã ẩn danh là mô tả chung về bộ dữ liệu, không đo từ file.

## 2026-10-26 09:55 GMT+07:00 — Extend section 4 commentary

- Report updated: `docs/report.md` mục 4 (Nhận xét)
- Command/script: inline `.venv/bin/python` (pandas crosstab `order_dow` × `order_hour_of_day`, chuẩn hoá theo ngày) — not saved as script
- Input/source: `data/orders_prior.csv`
- Parameters/seed: not applicable
- Output: `docs/report.md`
- Recorded values: ngày 0 + 1 chiếm 34,67% số đơn; giờ cao điểm theo ngày: ngày 0 và 6 lúc 14 giờ (9,05% và 8,62% đơn của ngày), ngày 1–5 lúc 10 giờ (8,24% – 9,52%); tỉ lệ giờ 10 / giờ 3 ≈ 53,1 lần
- Tests: not applicable
- Note: not applicable

## 2026-11-01 09:52 GMT+07:00 — Clarify section 13 sample metrics

- Report updated: `docs/report.md` mục 13 (chuẩn hoá bảng định nghĩa và công thức tính các chỉ số mẫu)
- Command/script: not applicable
- Input/source: `docs/repeat_summary.json`
- Parameters/seed: not applicable
- Output: `docs/report.md`
- Recorded values: 131.209 khách train; 20.641.991 dòng prior của mẫu; 8.474.661 cặp duy nhất (khách, sản phẩm); 1.384.617 dòng train, 828.824 dòng mua lại (59,86%); mean 6,32 sản phẩm mua lại/đơn; xác suất mua lại theo cặp 9,78%
- Tests: not applicable
- Note: chuyển danh sách số liệu rời rạc thành bảng có mô tả cách tính và công thức đối chiếu, không thay đổi số liệu gốc.

## 2026-11-01 11:12 GMT+07:00 — Merge section 16 into section 0 and renumber sections

- Report updated: `docs/report.md` mục 0 (thêm mục 0.1 Quy mô bảng và số thực thể từ mục 16 cũ), xóa mục 16 cũ và đánh số lại mục 16–24
- Command/script: not applicable
- Input/source: `docs/report.md`
- Parameters/seed: not applicable
- Output: `docs/report.md`
- Recorded values: 49.688 sản phẩm catalog, 49.677 sản phẩm prior, 134 aisle, 21 department; phân phối sản phẩm theo 21 department; Figure 17 overview
- Tests: not applicable
- Note: ghép nội dung quy mô bảng và số thực thể lên mục 0 để nhóm toàn bộ thông tin tổng quan dataset vào đầu tài liệu; sửa số thứ tự các mục 17–25 thành 16–24.

## 2026-11-01 15:09 GMT+07:00 — Complete section 20 introductory framing

- Report updated: `docs/report.md` mục 20 (Nhóm hành vi khách hàng)
- Command/script: not applicable
- Input/source: `docs/customer_summary.json`
- Parameters/seed: not applicable
- Output: `docs/report.md`
- Recorded values: 4 đặc trưng phân tích (`mean_gap`, `mean_basket`, `distinct_products`, `reorder_rate`); biến đổi `log1p` và z-score; n = 206.209 khách
- Tests: not applicable
- Note: bổ sung hoàn chỉnh đoạn văn mở đầu và 4 câu hỏi định hình 4 đặc trưng hành vi khách hàng ở mục 20.

## 2026-11-24 20:15 GMT+07:00 — Trực quan hồ sơ khách hàng bằng PCA, t-SNE và UMAP

- Cập nhật `docs/report.md` mục 25 với Figure 26, cấu hình phép chiếu và số liệu. Thêm đầu ra vào bảng file ở mục 26.
- Lệnh chạy là `MPLCONFIGDIR=/tmp/instacart-matplotlib OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMBA_NUM_THREADS=2 .venv/bin/python src/visualize_customer_embeddings.py --sample-size 5000`.
- Nguồn gồm `data/orders.csv` lọc `eval_set == prior`, `data/order_products__prior.csv` và `config/project.toml`. Đọc bảng sản phẩm theo khối 4.000.000 dòng.
- Chia `user_id` theo 70/15/15 với seed 42. Fit `StandardScaler` trên tập huấn luyện sau khi áp dụng `log1p` cho `mean_gap`, `mean_basket` và `distinct_products`. `reorder_rate` được đưa vào bước chuẩn hóa ở dạng tỷ lệ. Lấy 5.000 khách từ tập huấn luyện không hoàn lại với seed 43. Dùng PCA với SVD toàn phần, t-SNE với `perplexity=30`, `max_iter=1000`, `init=pca` và UMAP với `n_neighbors=30`, `min_dist=0.1`, `metric=euclidean`, `compatibility_layout=True`. Hai phép chiếu ngẫu nhiên dùng seed 42.
- Đầu ra gồm `docs/figures/fig_customer_embeddings.pdf`, `docs/figures/fig_customer_embeddings.png`, `docs/customer_embeddings_summary.json`, `artifacts/customer_split.csv` và `artifacts/customer_embeddings.csv`.
- Ghi vào báo cáo số khách của ba tập theo thứ tự huấn luyện, chọn cấu hình và đánh giá cuối là 144.346, 30.931 và 30.932. PC1 và PC2 giải thích lần lượt 47,32% và 31,17% phương sai, tổng 78,49%. Trong mẫu có 207 khách với `mean_gap = 30` ngày và 77 khách có tỷ lệ mua lại bằng 0%.
- Đối soát danh sách `user_id` của mẫu với tập huấn luyện và tái tạo đúng thứ tự mẫu từ seed 43. Kiểm tra bản PDF vector ở khổ 183 mm, font nhúng DejaVu Sans và PNG 300 dpi. Xem bản render PDF ở kích thước xuất bản để kiểm tra nhãn, trục và vùng dữ liệu của cả bốn panel.

## 2026-11-24 20:26 GMT+07:00 — Tạo báo cáo trực quan hồ sơ khách hàng

- Cập nhật mục 25 của `docs/report.md` thành bản tóm tắt có liên kết và thêm báo cáo riêng vào bảng file ở mục 26.
- Lệnh chạy phân tích và tham số mới đều là `not applicable`. Các số liệu, hình và cấu hình lấy từ lần chạy lúc 20:15.
- Nguồn gồm `docs/report.md` mục 25, `docs/customer_embeddings_summary.json` và `docs/figures/fig_customer_embeddings.pdf` cùng bản PNG.
- Tạo `docs/customer-embeddings-report.md` với dữ liệu đầu vào, cấu hình, Hình 26, kết quả và lệnh tái lập.
- Đối chiếu mẫu 5.000 khách, phương sai PCA 78,49% trên hai trục, 207 khách có `mean_gap = 30` ngày và 77 khách có tỷ lệ mua lại bằng 0% với số liệu lần chạy.

## 2026-11-24 20:41 GMT+07:00 — Vẽ histogram và boxplot cho bốn đặc trưng phân cụm

- Cập nhật `docs/report.md` mục 25, bảng file ở mục 26 và Hình 27 trong báo cáo trực quan riêng.
- Lệnh chạy là `MPLCONFIGDIR=/tmp/instacart-matplotlib .venv/bin/python src/visualize_customer_feature_distributions.py`.
- Nguồn gồm `artifacts/customer_embeddings.csv`, `artifacts/customer_split.csv` và `docs/customer_embeddings_summary.json`. Đối soát cả 5.000 khách của Hình 26 với tập huấn luyện.
- Dùng cùng mẫu đã lấy với seed 43. Lượt vẽ dùng 30 khoảng bằng nhau cho mỗi histogram và râu hộp theo quy tắc 1,5 IQR. Tỷ lệ mua lại được biểu diễn theo phần trăm. Seed mới là `not applicable`.
- Đầu ra gồm `docs/figures/fig_customer_clustering_feature_distributions.pdf`, `docs/figures/fig_customer_clustering_feature_distributions.png` và `docs/customer_feature_distributions_summary.json`. Cập nhật `docs/customer-embeddings-report.md` cùng bản PDF.
- Trung vị và Q1–Q3 lần lượt là 14,56 ngày (9,36–20,40), 9,00 sản phẩm/đơn (5,70–13,13), 47 sản phẩm khác nhau (25–85) và 50,00% mua lại (32,87–64,88%). Số khách ngoài râu tương ứng là 0, 137, 272 và 0.

## 2026-11-24 21:08 GMT+07:00 — Đo thời gian chạy một cấu hình K-means

- Cập nhật mục 25 của `docs/report.md` với thời gian từng bước và tổng thời gian.
- Đọc `data/orders.csv` và `data/order_products__prior.csv` qua `_load_profiles` trong `src/visualize_customer_embeddings.py`. Dùng `split_customer_ids` trong `src/instacart_mining/evaluation/customer_split.py` để chia theo `user_id` với tỷ lệ 70/15/15 và seed 42.
- Chạy đoạn lệnh bên dưới từ thư mục gốc trên Intel Core i5-9400F với scikit-learn 1.9.1. `perf_counter` đo thời gian thực sau khi import thư viện. Seed cho K-means và mẫu Silhouette là 42.
- Đầu ra là stdout và `docs/report.md` mục 25. Artifact mô hình là `not applicable`.
- Ghi 40,038 giây tạo hồ sơ của 206.209 khách, 0,200 giây chia tập và tiền xử lý, 0,970 giây fit trên 144.346 khách, 0,338 giây gán nhãn 30.931 khách và tính Silhouette trên mẫu 5.000 khách. Tổng thời gian là 41,547 giây.

```bash
PYTHONPATH=src OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -u - <<'PY'
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from eda_customers import LOG_FEATURES
from instacart_mining.evaluation.customer_split import split_customer_ids
from visualize_customer_embeddings import _load_profiles

started = perf_counter()
profiles = _load_profiles(Path("data/orders.csv"), Path("data/order_products__prior.csv"))
after_profiles = perf_counter()
print(f"profiles={len(profiles):,} profiles_seconds={after_profiles - started:.3f}", flush=True)

splits = split_customer_ids(profiles.index, seed=42)
profiles[LOG_FEATURES] = np.log1p(profiles[LOG_FEATURES])
train = profiles.loc[splits.eq("train")]
validation = profiles.loc[splits.eq("validation")]
scaler = StandardScaler()
x_train = scaler.fit_transform(train)
x_validation = scaler.transform(validation)
after_preprocessing = perf_counter()

model = KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42, algorithm="lloyd")
model.fit(x_train)
after_fit = perf_counter()
labels = model.predict(x_validation)
silhouette_score(x_validation, labels, sample_size=5000, random_state=42)
finished = perf_counter()

print(f"train={len(train):,} validation={len(validation):,}")
print(f"preprocessing_seconds={after_preprocessing - after_profiles:.3f}")
print(f"fit_seconds={after_fit - after_preprocessing:.3f}")
print(f"validation_seconds={finished - after_fit:.3f}")
print(f"total_seconds={finished - started:.3f}")
PY
```

## 2026-11-24 21:20 GMT+07:00 — Xuất bảng đặc trưng chuẩn hóa cho K-means

- Cập nhật `docs/report.md` mục 25 với bảng đặc trưng đã chuẩn hóa và kết quả kiểm tra đọc bảng để fit K-means. Thêm CSV vào mục 26.
- Lệnh chạy là `MPLCONFIGDIR=/tmp/instacart-matplotlib .venv/bin/python src/export_customer_clustering_features.py`.
- Nguồn gồm `config/project.toml`, `data/orders.csv` lọc `eval_set == prior` và `data/order_products__prior.csv`. Đối chiếu tập của từng `user_id` với `artifacts/customer_split.csv`.
- Chia `user_id` theo tỷ lệ 70/15/15 với seed 42. Áp dụng `log1p` cho `mean_gap`, `mean_basket` và `distinct_products`. Fit `StandardScaler` cho ba biến này và `reorder_rate` trên `train`, rồi dùng bộ tham số đó để biến đổi cả ba tập.
- Đầu ra là `artifacts/customer_clustering_features_scaled.csv`, gồm 206.209 dòng. Tập `train`, `validation` và `test` có lần lượt 144.346, 30.931 và 30.932 khách.
- Kiểm tra CSV có `user_id` duy nhất, đúng thứ tự bốn cột đặc trưng và mọi giá trị đặc trưng đều hữu hạn. Trung bình và độ lệch chuẩn tổng thể của từng cột trên `train` lần lượt là 0 và 1 trong sai số tuyệt đối `1e-12`.
- Kiểm tra bằng `.venv/bin/python` với `OMP_NUM_THREADS=4`, `OPENBLAS_NUM_THREADS=1` và `MKL_NUM_THREADS=1`. Đọc CSV qua `pandas.read_csv`, fit `KMeans(n_clusters=4, init="k-means++", n_init=10, random_state=42, algorithm="lloyd")` trên 144.346 dòng `train` và gán 30.931 nhãn trên `validation`, gồm đủ bốn mã cụm. Artifact mô hình là `not applicable`.

## 2026-11-24 21:23 GMT+07:00 — Chuẩn hóa trực tiếp mean_gap cho phân cụm

- Cập nhật `docs/report.md` mục 25 với cấu hình của bảng mới và xác định cấu hình đã dùng ở lượt đo K-means trước đó.
- Lệnh chạy là `MPLCONFIGDIR=/tmp/instacart-matplotlib .venv/bin/python src/export_customer_clustering_features.py`.
- Nguồn gồm `config/project.toml`, `data/orders.csv` lọc `eval_set == prior` và `data/order_products__prior.csv`. Kiểm tra dựa trên `artifacts/customer_split.csv` và 5.000 giá trị `mean_gap` ở đơn vị gốc trong `artifacts/customer_embeddings.csv`.
- Seed chia theo `user_id` là 42. `log1p` áp dụng cho `mean_basket` và `distinct_products`. `mean_gap` và `reorder_rate` đi trực tiếp vào `StandardScaler`. Fit scaler cho bốn đặc trưng trên tập `train` rồi áp dụng cho cả ba tập.
- Xuất lại `artifacts/customer_clustering_features_scaled.csv` với 206.209 dòng, gồm 144.346 khách `train`, 30.931 khách `validation` và 30.932 khách `test`.
- Kiểm tra với `.venv/bin/python`: khôi phục `mean_gap` gốc với dtype `float32` từ CSV trực quan hóa, đối chiếu theo `user_id` rồi xác nhận cột mới là biến đổi tuyến tính với hệ số góc dương trên cả 5.000 dòng. Bốn cột trên tập `train` có trung bình 0 và độ lệch chuẩn tổng thể 1 trong sai số tuyệt đối `1e-12`. Kiểm tra SHA-256 bằng `cut -d, -f1,2,4-6 artifacts/customer_clustering_features_scaled.csv | sha256sum` xác nhận năm cột còn lại trùng bản xuất lúc 21:20.

## 2026-11-24 21:29 GMT+07:00 — Khảo sát số cụm K-means từ 2 đến 8

- Cập nhật `docs/report.md` mục 25 với bảng Silhouette và kích thước cụm trên `validation`. Thêm JSON vào danh sách file ở mục 26.
- Lệnh chạy là `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_kmeans_search.py`.
- Nguồn gồm `config/project.toml` và `artifacts/customer_clustering_features_scaled.csv` xuất lúc 21:23. Đọc `split` và `mean_gap`, `mean_basket`, `distinct_products`, `reorder_rate` đã chuẩn hóa trực tiếp từ CSV. Chỉ `mean_basket` và `distinct_products` đã qua `log1p` ở bước xuất.
- Thử `k` từ 2 đến 8 với `k-means++`, Lloyd, `n_init=10` và seed 42. Fit trên 144.346 khách `train`. Dùng một mẫu chung 5.000 khách lấy không hoàn lại từ `validation` với seed 42 để tính Silhouette Euclid. Đếm số khách từng cụm trên toàn bộ 30.931 khách `validation`.
- Đầu ra là `artifacts/kmeans_search.json`, kèm SHA-256 của CSV nguồn, phiên bản thư viện, cấu hình và số khách theo mã cụm của từng `k`.
- Silhouette theo thứ tự `k=2–8` lần lượt là 0,2842, 0,2706, 0,2394, 0,2393, 0,2319, 0,2172 và 0,2183. Hai cụm ở `k=2` có 13.688 và 17.243 khách.
- Đối soát tổng số khách của từng cấu hình với kích thước tập `validation` và SHA-256 của dữ liệu đầu vào. `pytest` đạt 22 kiểm thử. Ruff và `compileall` hoàn tất.

## 2026-11-24 21:45 GMT+07:00 — Kiểm tra Silhouette theo khách cho K-means k=2

- Cập nhật `docs/report.md` mục 25 với phân vị và số điểm Silhouette âm cho `k=2`.
- Đọc `artifacts/kmeans_search.json` và `artifacts/customer_clustering_features_scaled.csv`. Xác nhận SHA-256 của CSV trùng với lượt khảo sát `k`.
- Chạy lệnh bên dưới. Dùng lại bốn đặc trưng, cấu hình Lloyd, `k-means++`, `n_init=10` và seed 42. Fit trên 144.346 khách `train` và tính `silhouette_samples` Euclid trên cùng mẫu 5.000 khách `validation` từ lượt khảo sát.
- Đầu ra là stdout và `docs/report.md` mục 25. Trung vị 0,2998, Q1–Q3 0,1707–0,4089 và 279 khách (5,58%) có điểm dưới 0. Trung bình 0,28423772039130807 khớp với artifact khảo sát trong sai số tuyệt đối `1e-12`.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python - <<'PY'
import json
from hashlib import file_digest
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_samples

run = json.loads(Path("artifacts/kmeans_search.json").read_text())
features = run["features"]
with Path(run["input"]).open("rb") as source:
    assert file_digest(source, "sha256").hexdigest() == run["input_sha256"]
    source.seek(0)
    data = pd.read_csv(source, usecols=["split", *features], float_precision="round_trip")
train = data.loc[data["split"].eq("train"), features]
validation = data.loc[data["split"].eq("validation"), features]
seed = run["seed"]
sample_idx = np.random.RandomState(seed).permutation(len(validation))[:run["silhouette"]["sample_size"]]
sample = validation.iloc[sample_idx]
model = KMeans(n_clusters=2, random_state=seed, **run["kmeans"]).fit(train)
labels = model.predict(sample)
scores = silhouette_samples(sample, labels, metric=run["silhouette"]["metric"])
original = next(result for result in run["results"] if result["k"] == 2)
np.testing.assert_allclose(scores.mean(), original["silhouette"], rtol=0, atol=1e-12)
print("sample", len(scores), "mean", scores.mean(), "quantiles", np.quantile(scores, [0.25, 0.5, 0.75]))
print("negative", int((scores < 0).sum()), "pct", 100 * (scores < 0).mean())
PY
```

## 2026-11-24 21:53 GMT+07:00 — Vẽ Silhouette, PCA và xuất hồ sơ cụm cho K-means k=2 và k=3

- Cập nhật `docs/report.md` mục 25 với Hình 28, Hình 29, Silhouette và bảng hồ sơ cụm. Thêm đầu ra vào mục 26 và liên kết trong `FINAL.md`.
- Lệnh chạy là `MPLCONFIGDIR=/tmp/instacart-matplotlib OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/visualize_kmeans_diagnostics.py`.
- Nguồn gồm `artifacts/kmeans_search.json`, `artifacts/customer_clustering_features_scaled.csv`, `data/orders.csv` lọc `eval_set == prior`, `data/order_products__prior.csv` và `config/project.toml`. Đối soát SHA-256 của CSV chuẩn hóa với lượt khảo sát trước khi fit.
- Fit K-means `k=2` và `k=3` cùng PCA SVD toàn phần trên 144.346 khách `train`. K-means dùng `k-means++`, Lloyd, `n_init=10`, seed 42. Hai hình dùng cùng 5.000 khách `validation` lấy không hoàn lại với seed 42. Hồ sơ ghép theo `user_id` trên toàn bộ 30.931 khách `validation` cho từng `k` và tổng hợp trung vị, Q1 và Q3 ở đơn vị gốc.
- Hai hình dành cho một cột rộng 89 mm. Silhouette cao 57 mm và PCA cao 66 mm. Mỗi hình có hai panel trên một hàng. Xuất `docs/figures/fig_kmeans_silhouette.pdf`/`.png`, `docs/figures/fig_kmeans_pca.pdf`/`.png`, `artifacts/kmeans_plot_data.csv`, `artifacts/kmeans_cluster_profiles.csv` và `docs/kmeans_diagnostics_summary.json`.
- Silhouette trung bình `k=2` và `k=3` lần lượt là 0,2842 và 0,2706. Điểm âm lần lượt là 279 (5,58%) và 205 (4,10%). PC1 và PC2 giải thích 48,57% và 30,06% phương sai trên `train`. Xuất 5 hồ sơ cụm với số khách theo thứ tự mã cụm là 13.688 và 17.243 cho `k=2`, 11.111, 6.611 và 13.209 cho `k=3`.
- Đối soát trung bình Silhouette và số khách từng cụm với lượt khảo sát. Codex kiểm tra trực quan PDF ở kích thước 89 mm với `pdftoppm -r 150` ở bản màu và thang xám. Kiểm tra trục và legend, font DejaVu Sans nhúng, PDF vector và PNG 300 dpi.

## 2026-11-27 01:32 GMT+07:00 — Benchmark Apriori against FP-Growth

- Report updated: `docs/report.md` thêm mục 24 và Figure 26; đổi mục "File sinh ra" thành mục 25; thêm script/file vào mục 25 và danh sách mục ở đầu report
- Command/script: `.venv/bin/python src/benchmark_rules.py`
- Input/source: `data/order_products__prior.csv`, `data/orders_prior.csv`, `config/project.toml`
- Parameters/seed: seed 42 (lấy mẫu đơn `prior`); mẫu 10.000 / 25.000 / 50.000 / 100.000 / 200.000 đơn; min_support 1% / 0,5% / 0,2%; top 1.000 sản phẩm theo số đơn trên toàn bộ `prior`; `max_len = 3`; mlxtend 0.25.0; mỗi lần chạy trong tiến trình riêng, giới hạn 3.000 MB và 300 giây; Apriori không chạy ở mẫu lớn hơn khi đã hết bộ nhớ ở mẫu nhỏ hơn cùng ngưỡng
- Output: `docs/figures/fig_rules_benchmark.pdf`/`.png`, `docs/rules_benchmark.json`
- Recorded values: 15 cấu hình; 6/6 lần cả hai cùng chạy xong cho cùng tập phổ biến và support; Apriori hết bộ nhớ tại 10.000 đơn (0,2%), 50.000 đơn (0,5%), 200.000 đơn (1%); thời gian Apriori / FP-Growth 2,2 – 3,0 lần (1%) và 11,8 – 12,9 lần (0,5%); RAM 9,3 – 29,1 lần (1%) và 50,1 – 107,6 lần (0,5%); FP-Growth chạy xong 15/15 cấu hình, lâu nhất 7,73 giây và 217,5 MB (200.000 đơn, 0,2%)
- Tests: `tests/test_transactions.py` (8 test), `tests/test_association.py` (8 test); `python -m pytest` 32 passed; `ruff check src tests` passed
- Note: thời gian chỉ tính bước tìm tập phổ biến; RAM là VmHWM trừ VmRSS lúc bắt đầu của tiến trình con (Linux).

## 2026-11-27 21:19 GMT+07:00 — Kiểm tra PCA loading và phân hoạch PC1 của baseline K-means

- Mục report cập nhật: `docs/report.md`, mục 25, tiểu mục "Kiểm tra PCA và phân hoạch bằng ngưỡng PC1 của baseline K-means"; thêm Hình 34, loading matrix, phổ phương sai, profile trung vị và đối chiếu ngưỡng PC1.
- Lệnh chạy: `MPLCONFIGDIR=/tmp/instacart-matplotlib OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/check_customer_engagement.py`.
- Input/source: `artifacts/kmeans_search.json`, `artifacts/customer_clustering_features_scaled.csv`, `artifacts/kmeans_cluster_profiles.csv`, `data/orders.csv` lọc `prior`, `data/order_products__prior.csv`, `config/project.toml`; SHA-256 bảng chuẩn hóa `ced1f576c58c39dae5141dd27f5cd4291fd77176e2774119338b109cb7a38a29`. Không ghi vào dữ liệu nguồn.
- Tham số/seed: bốn feature `mean_gap`, `mean_basket`, `distinct_products`, `reorder_rate`; `log1p` chỉ cho giỏ và số sản phẩm; scaler/PCA/K-means fit trên 144.346 khách train. Validation 30.931 khách; test không đánh giá. PCA full SVD, dấu PC theo hệ số lớn nhất về trị tuyệt đối. K-means `k=2,3`, `k-means++`, Lloyd, `n_init=10`, seed 42. Cùng mẫu 5.000 khách validation từ `RandomState(42).permutation`; Silhouette của cả hai phân hoạch tính trong không gian baseline 4D. Ngưỡng PC1 là trung điểm tâm K-means 1D fit trên train. Sampling thêm, imputation và kiểm định suy luận: not applicable.
- Output: `docs/customer_engagement_summary.json`; `artifacts/engagement_pca_coefficients.csv`, `engagement_pca_loadings.csv`, `engagement_pca_variance.csv`, `engagement_cluster_profiles.csv`, `engagement_standardized_profiles.csv`, `engagement_validation_assignments.csv`, `engagement_silhouette_samples.csv`, `engagement_spearman.csv`; `docs/figures/fig_customer_engagement_diagnostics.pdf` và `.png`. Các CSV đều nằm trong `artifacts/` theo cấu hình ignore sẵn có.
- Số liệu ghi: phương sai PC1–PC4 48,5651% / 30,0615% / 16,3754% / 4,9980%. Loading PC1 theo thứ tự feature -0,5871 / 0,7639 / 0,9078 / 0,4363; PC2 -0,5947 / -0,5487 / -0,2565 / 0,6942. ARI của ngưỡng PC1 so với baseline k=2 là 0,9415, độ khớp 98,5161% (459 nhãn khác), Silhouette 0,285797 so với 0,284238. Với k=3: ARI 0,3611, độ khớp 71,0194% (8.964 nhãn khác), Silhouette 0,193478 so với 0,270573. Tỷ trọng between-cluster SS ở PC1: 99,8199% cho k=2 và 66,9545% cho k=3. Profile trung vị và Q1–Q3 khớp CSV cũ ở sai số 1e-12; bảng chuẩn hóa tái tạo từ prior khớp đầu vào ở sai số 1e-12 trên train và validation.
- Rà soát bốn vòng trong cùng agent: (1) phân biệt eigenvector/coefficient với loading tương quan, thử tái tạo dữ liệu và so trực tiếp Pearson; (2) scaler/PCA/ngưỡng chỉ fit train, profile nối theo user_id, giữ nguyên missing policy và prior; (3) kiểm tra tỷ lệ phương sai, số khách, miền loading và profile có Q1–Q3; (4) nhãn tùy ý được ghép một-một, so Silhouette trên cùng khách và cùng 4D, không suy ra p-value từ các nhóm tạo bởi chính feature. Đây là thống kê mô tả một seed, không phải kiểm định latent factor.
- Kiểm tra: pytest 34 passed; Ruff và compileall thành công. Lượt chạy đầu dừng ở đối soát dtype chỉ mục cluster int32 trong bộ nhớ với int64 từ CSV; đã so giá trị chỉ mục mà không bắt buộc độ rộng integer và chạy lại toàn script thành công. Không thay đổi dữ liệu/phân hoạch để xử lý lỗi đó.
- QA hình: Codex xem PDF được render bằng `pdftoppm`; trang 183 × 69 mm, bốn panel, font DejaVu Sans nhúng, PNG 2161 × 814 pixel tại 300 dpi; kiểm tra nhãn, phạm vi, màu, legend và median/IQR. Đánh giá trực quan của agent, không phải xác nhận của người dùng. Các conflict marker có sẵn trong report/log không được xử lý trong thay đổi này.


## 2026-11-28 14:49 GMT+07:00 — Feature phong cách và chẩn đoán cửa sổ recent 3/5/10

- Mục report cập nhật: `docs/report.md`, mục 25, tiểu mục “Đặc trưng phong cách mua hàng và chẩn đoán cửa sổ gần nhất”; thêm Hình 35–38 và bảng QC/cửa sổ/phân phối/phép biến đổi/Spearman.
- Lệnh: `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/export_customer_style_features.py`; rebuild sau numeric QA với `--rebuild`; `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLCONFIGDIR=/tmp/instacart-matplotlib .venv/bin/python src/analyze_customer_style_measurements.py`.
- Input/source: `data/orders.csv` lọc prior, `data/order_products__prior.csv`, `artifacts/customer_split.csv`, `artifacts/customer_clustering_features_scaled.csv`, `config/project.toml`; hash nguồn/output và phiên bản trong hai manifest. Không ghi dữ liệu gốc hoặc baseline.
- Tham số/seed: W=3/5/10; W=5 lưu trong bảng 12 scalar; eligibility order_number>=2; ngắn hơn W dùng hiện có; quantile linear; chunk 1.000.000; 64 partition theo user. Giữ split 70/15/15 seed 42, train 144.346, validation 30.931, test 30.932. Chẩn đoán toàn train và cohort train eligible>=10 gồm 65.614. Lấy mẫu, imputation, kiểm định suy luận và lượt fit K-means/GMM mới: not applicable. Equality atol 1e-12, rtol 0; transforms chỉ chẩn đoán.
- Output: `artifacts/customer_style_features.csv`, `customer_style_profiles.csv`, `customer_prior_order_features.csv`, schema/manifest; `customer_recent_windows.csv`, `recent_window_measurement_summary.csv`, `recent_window_pairwise_comparisons.csv`, `customer_style_distribution_stats.csv`, `customer_style_transform_diagnostics.csv`, `customer_style_spearman.csv`, IDs train và manifest chẩn đoán. Hình `docs/figures/fig_recent_window_measurement`, `fig_style_dispersion_distributions`, `fig_style_bounded_distributions`, `fig_style_feature_dependence`, mỗi basename có PDF/PNG.
- Số liệu: 206.209 khách; 3.214.874 prior orders; 32.434.489 item rows; 12 candidate+31 profiling shares; baseline max error 0. Coverage W=3/5/10: 88,39%/70,94%/45,46%; median delete-one toàn train=6,17/3,94/2,46 đpt. Cohort ≥10: median span 21/43/99 ngày mã hóa; delete-one 5,35/3,20/1,69 đpt. Skew basket_iqr 1,677→−0,207 qua log1p; excess kurtosis trend 24,453→1,876 qua signed-log1p. Mọi giá trị là thống kê mô tả, chưa chọn W hoặc scaler cuối.
- Numeric QA: tái hiện OLS slope bằng 0 nhận −7,8e−18 và daytime share toàn ban ngày nhận1,0000000000000002; thêm test RED rồi sửa bằng sufficient statistics số nguyên và count/n_orders. Hai test GREEN; rebuild toàn cache; baseline max error vẫn 0. Không clip, impute hoặc loại dòng để sửa số liệu.
- Kiểm tra trước review: pytest 47 passed; Ruff/compileall thành công. Giữ nguyên conflict marker có sẵn trong report/log.
- Review độc lập: reviewer gpt-6.2-astra xác nhận IDs, grid W, W5, train IDs và hash; phát hiện round-trip float32 CSV sai khác baseline lớn nhất 1,077242e-7. Đã thêm test RED cho mean gap không biểu diễn chính xác, mở rộng giá trị float32 sang float64 trước ghi và thêm guard sau đọc CSV; test GREEN và full rebuild. Bổ sung số gap chạm trần/split trong window output và schema đủ công thức/đơn vị/dtype/role. Thêm test RED→GREEN cho manifest thiếu output/status và grid khách×W thiếu/trùng/khác IDs, tránh cache hoặc mẫu số không đầy đủ được chấp nhận. Các thống kê cửa sổ hiện tại không thay đổi sau sửa.
- Kiểm tra sau sửa: pytest 54 passed, Ruff và compileall thành công; toàn bộ lượt fit clustering mới bằng 0.
- QA artifact cuối: xác thực mọi output SHA-256 ở cả hai manifest; đọc CSV bằng round_trip và tái scaling bốn biến, max error 0; đối soát đủ user×W, split, W5, n_recent_orders, n_capped_gaps/cờ cap, miền scalar và tổng vector.
- QA hình cuối: xem cả bốn PDF render bằng `pdftoppm -r 150`, kiểm tra toàn miền, nhãn/đơn vị, palette, legend và font DejaVu Sans nhúng. Mỗi PDF rộng 183 mm; `pdfimages -list` không có raster nhúng; PNG 300 dpi lần lượt 2161×814 (cửa sổ), 2161×1618 (độ dao động), 2161×1110 (tỷ lệ), 2161×1287 (quan hệ). Tắt raster mặc định của colorbar và viền theo màu face để tránh đường nối khi render; không sửa hình thủ công.
- Lượt cuối: full cache 63,70 giây; phân tích/vẽ 18,49 giây. Kiểm tra cuối pytest 54 passed, Ruff/compileall thành công; review đã xử lý toàn bộ phát hiện, không có mục hoãn.

## 2026-11-28 17:29 GMT+07:00 — So sánh style clustering và hai ablation

- Report: mục25, bảng37 lượt, hai ablation, profile và Hình39–40.
- Lệnh: các lệnh prepare/run/summarize/write_style_clustering_report.py ghi trong report; OMP4/OPENBLAS1/MKL1; pilot3 model được tái dùng.
- Input: customer_style_features.csv, customer_style_profiles.csv, customer_split.csv và manifest prior trong artifacts/; config/project.toml.
- Tham số/seed: 12/11/10 feature; log3 biến/signed-logtrend/StandardScaler train-only; k2–8, GMM tied/full, seed42 khảo sát và43/44 lặp; sample5000validation cố định; test không đánh giá. Imputation, resampling và kiểm định: not applicable.
- Output: artifacts/style_clustering/{prepared,runs,summary.json,metrics.csv,ablation_pairs.csv,initialization_pairs.csv,cluster_profiles.csv,analysis_manifest.json}; docs/figures/fig_style_clustering_{grid,ablations}.pdf/.png.
- Số liệu:37/37 lượt hội tụ; K-means k3 Silhouette0.174151; GMM full k2 Silhouette0.161696. Seed42 bỏconcentration: K-means delta common10=+0.004597, ARI0.792391, eta²0.422149→0.355711; GMM delta−0.000131, ARI0.998829, eta²0.571662→0.571704.
- Review: reviewer độc lập không chạy được do quota; kiểm tra trực tiếp công thức/scope/cache và tests bởi agent chính. Kết quả kiểm tra/QA cuối ghi bổ sung dưới đây; không có xác nhận độc lập.
- Kiểm tra cuối: pytest 61 passed; Ruff và compileall thành công. Xác thực hash output; tái dự đoán37 model khớp labels đã lưu, score từng khách khớp mean; ma trận train mean0/std1 và ba biến thể đúng subset ở mọi split. Thử resume37 lượt với hàm fit bị khóa: tất cả tái dùng checkpoint, không fit lại. Tổng fit ghi nhận353,21s.
- QA: hai figure183mm, bốn panel/hình; PDF không chứa ảnh raster nhúng, font DejaVu Sans nhúng; PNG300dpi. Đã xem preview thật. Guide Markdown/PDF9 trang cập nhật A2 và cache; sửa độ rộng bảng bốn cột rồi kiểm tra lại trang7/8. Review cuối bởi tác giả; reviewer độc lập bị quota trước khi thực hiện.

## 2026-11-28 18:51 GMT+07:00 — So sánh style clustering và hai ablation

- Report: mục25, bảng37 lượt, hai ablation, profile và Hình39–40.
- Lệnh: các lệnh prepare/run/summarize/write_style_clustering_report.py ghi trong report; OMP4/OPENBLAS1/MKL1; pilot3 model được tái dùng.
- Input: customer_style_features.csv, customer_style_profiles.csv, customer_split.csv và manifest prior trong artifacts/; config/project.toml.
- Tham số/seed: 12/11/10 feature; log3 biến/signed-logtrend/StandardScaler train-only; k2–8, GMM tied/full, seed42 khảo sát và43/44 lặp; sample5000validation cố định; test không đánh giá. Imputation, resampling và kiểm định: not applicable.
- Output: artifacts/style_clustering/{prepared,runs,summary.json,metrics.csv,ablation_pairs.csv,initialization_pairs.csv,cluster_profiles.csv,analysis_manifest.json}; docs/figures/fig_style_clustering_{grid,ablations}.pdf/.png.
- Số liệu:37/37 lượt hội tụ; K-means k3 Silhouette0.174151; GMM full k2 Silhouette0.161696. Seed42 bỏconcentration: K-means delta common10=+0.004597, ARI0.792391, eta²0.422149→0.355711; GMM delta−0.000131, ARI0.998829, eta²0.571662→0.571704.
- Review: reviewer độc lập không chạy được do quota; kiểm tra trực tiếp công thức/scope/cache và tests bởi agent chính. Kết quả kiểm tra/QA cuối ghi bổ sung dưới đây; không có xác nhận độc lập.

## 2026-11-28 18:51 GMT+07:00 — Gộp xung đột report và khôi phục kết quả đã lưu

- Mục report: mục lục, tổng quan0, phân tích khách hàng24, thí nghiệm37 lượt tại25, danh sách artifact26.
- Lệnh: Python parser gộp ba conflict block; `.venv/bin/python src/write_style_clustering_report.py`; kiểm tra marker và thứ tự heading bằng Python.
- Input/source: docs/report.md trước sửa (snapshot /tmp/instacart-report-before-conflict-resolution.md); các JSON/CSV đã có trong artifacts/style_clustering/.
- Tham số/seed: not applicable; không fit, không tính lại metric. Giữ nội dung tổng quan của upstream, phân tích mới của stash và hợp danh sách artifact theo đường dẫn.
- Output: docs/report.md; sửa heading trong src/write_style_clustering_report.py để lần tái tạo tiếp theo giữ cấu trúc mục25.
- Số liệu: khôi phục nguyên bảng37 lượt/Hình39–40 từ artifact đã chạy; không bổ sung số đo mới.
- Kiểm tra: không còn conflict marker trong report; đủ một chuỗi mục0–26 và một cặp marker cho kết quả37 lượt; giữ PCA, chẩn đoán feature và artifact của cả hai phía.

## 2026-11-28 21:41 GMT+07:00 — Full12 weighting pilot checkpoint

- Report: mục 25.1, protocol prefix, cohort, cache, thời gian và execution matrix.
- Lệnh: `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/prepare_full12_weighting_inputs.py`; cùng biến môi trường chạy `src/run_full12_weighting_pilot.py`; `.venv/bin/python src/finalize_full12_weighting_pilot.py` xuất báo cáo từ checkpoint, không fit lại.
- Input/source: artifacts/customer_style_features.csv, customer_prior_order_features.csv, customer_split.csv; data/order_products__prior.csv; config/project.toml. Hash nguồn/producer trong manifest.
- Tham số/seed: seed42; inner80/20 trong official train; E3/StandardScaler inner-fit-only; prefix5/10/20 cùng cohort train≥20; recent tối đa5 đơn hợp lệ; 8 K-means và2 GMM k3; scoring5.000.
- Output: artifacts/full12_feature_weighting/pilot/; docs/report.md; docs/execution-log.md. Hình mới: not applicable.
- Số liệu: 10/10 hội tụ; preflight26.179s, model phase51.658s; peak RSS904515584B; peak distance cache600000384B; cohort35.425, prefixrows106.275; Tier1 canonical760, còn750; Tier2 trần345, chưa chạy.
- Kiểm tra: 69 pytest passed, Ruff và compileall passed; parent kiểm tra10 hash checkpoint, dự đoán từ model khớp nhãn, cohort đúng; bốn artifact cũ giữ hash. Summary được tái tạo sau lỗi ghép đường dẫn; dự báo sửa dùng đủ preflight26,179s. Không sửa producer hash/checkpoint; automatic resume qua reporting revision chưa được xác thực.
- Phạm vi: không chạy batch/Tier2/Tier3, không đánh giá validation/test, chưa chọn bộ feature cuối. Dự báo có ngoại suy k/covariance; các quyết định adaptive/shortlist vẫn mở.

## 2026-11-28 21:59 GMT+07:00 — Hoàn thiện Tier 1 runner và xác minh resume

- Report: mục25.2, execution manifest và kiểm tra tương thích/resume, không bổ sung kết quả phân cụm mới.
- Lệnh/script: `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_full12_weighting_tier1.py --mode prepare`; cùng env chạy `--mode verify-resume`; `.venv/bin/python -m pytest -q`; `.venv/bin/python -m ruff check src tests`; `.venv/bin/python -m compileall -q src`; Python đọc artifact xuất runner_readiness.json và mục25.2.
- Input/source: artifacts/full12_feature_weighting/pilot/, artifacts/customer_style_features.csv, artifacts/customer_split.csv, config/project.toml; các nguồn khác chỉ kiểm tra hash theo preflight, không rebuild feature hoặc quét aggregate prior-items.
- Tham số/seed: E3, StandardScaler inner-fit-only; inner115.476/28.870, scoring5.000; seed42; giữ nguyên manifest760 và tham số model pilot. Audit Silhouette/DBI rtol1e-10/atol1e-12. Các fit fixture dùng dữ liệu tổng hợp trong pytest, không thuộc ledger nghiên cứu.
- Output: src/full12_tier1_engine.py, src/run_full12_weighting_tier1.py, tests/test_full12_tier1_runner.py, docs/full12-tier1-runner.md; artifacts/full12_feature_weighting/tier1/; docs/report.md và docs/execution-log.md. Figure: not applicable.
- Số liệu ghi:760 canonical, 102 representations,10 checkpoint pilot tương thích,750 pending,0 failed,0 fit mới trên dữ liệu nghiên cứu. Dispatcher resume khi khóa KMeans.fit/GaussianMixture.fit:10 reuse,0 fit,0 native-distance build. Checkpoint producer không đổi hash; predict/Silhouette/DBI khớp.
- Kiểm tra:82 pytest passed (15,75s), Ruff/compileall/diff whitespace passed. Thử worker subprocess thật trên fixture, gián đoạn rồi resume, cache chung một representation, giới hạn RAM/time và lock. Fingerprint numerical: 95467e52baa3b13e752598a265eff2449d520c2ebf4935f788c154c6946b4990.
- Thay đổi implementation: numerical signature tách phần summary; audit tương thích riêng thay vì ghi đè producer signature; giữ lịch sử preparation trước fit đầu tiên. Thêm weighted/native views dùng chung theo representation; K-means chạm max_iter được gắn cờ và dừng để review. Trạng thái lỗi/không hội tụ không được tự coi complete.
- Phạm vi:chưa chạy --mode run,750 lượt còn lại/Tier2/Tier3 chưa chạy; không đánh giá validation/test. Runtime và peak RAM toàn batch chưa đo; guard RSS lấy mẫu0,25s. Analysis common-pair/PCA/profiling và figures chưa sinh trong bước runner.

## 2026-11-28 22:45 GMT+07:00 — Đối soát và tổng hợp kết quả Tier 1

- Report: mục25.3, số lượt hoàn tất, tài nguyên và bảng cấu hình mô tả; chưa chọn feature.
- Lệnh/script: Python gọi load_context/load_completed đối soát760 checkpoint;
  `.venv/bin/python src/summarize_full12_tier1.py`.
- Input/source: artifacts/full12_feature_weighting/tier1/ và pilot/;
  các nguồn được xác thực theo preflight. Metrics/hash nguồn trong screening_summary.json.
- Tham số/seed: giữ canonical grid/inner-fit115.476/inner-screen28.870/scoring5.000;
  seed42, E3/StandardScaler inner-fit-only. Lấy mẫu mới/imputation/kiểm định: not applicable.
- Output: completion_audit.json, screening_summary.json, screening_overview.csv trong tier1/;
  docs/report.md, docs/execution-log.md. Figure: not applicable.
- Số liệu:760/760 hoàn tất và hội tụ (714KM,46GMM;10 pilot,750 mới);
  batch1858.48s, RSS0.954GiB;
  cache600000384B;760 checkpoint/2.280 payload hash hợp lệ.
- Kiểm tra: cohort, canonical config, nhãn/histogram và các metric số đã đối soát;
  không predict lại toàn760 model, không fit mới trong audit/tổng hợp.
- Phạm vi:Tier2/Tier3 và validation/test chưa chạy; bảng mô tả chưa là shortlist;
  common-pair/PCA/profiling và các phân tích chọn feature còn ở bước tiếp theo.

## 2026-11-28 23:09 GMT+07:00 — Đánh giá gợi ý mua kèm

- Report updated: `docs/report.md` mục 25, đánh giá validation và test.
- Command/script: `python src/evaluate_recommendation.py validation --k 5 --metric hit_rate`, sau đó `python src/evaluate_recommendation.py test`. Dùng Python 3.12 của runtime Codex với thư viện từ `.venv/Lib/site-packages`.
- Input/source: `rules.csv`, `products_top.csv`, `eval_validation.csv`, `eval_test.csv` và `run_config.json` trong `artifacts/association/v0/`.
- Parameters/seed: seed 42, top 1.000 sản phẩm, ẩn một món trên mỗi giỏ có ít nhất hai sản phẩm khác nhau, chọn theo Hit@5. Bộ luật FP-Growth gồm 1.771 luật từ 200.000 đơn prior, với support tối thiểu 0,001, confidence tối thiểu 0,1 và `max_len = 3`.
- Output: `validation.json`, `test.json`, giỏ ẩn và CSV chi tiết từng phương án trong `artifacts/association/v0/recommendation/`. Hai JSON lưu SHA-256 của các đầu vào.
- Recorded values: 62.121 giỏ validation và 62.243 giỏ test. Hit@5 validation lần lượt 5,5054%, 4,5299% và 5,1013% cho confidence-first, lift-first và độ phổ biến. Hit@5 test là 5,3596% cho confidence-first và 4,9628% cho độ phổ biến. Báo cáo ghi thêm Precision@5, MRR@5, độ phủ giỏ và số món ẩn thuộc catalog.
- Tests: `python -m pytest -q` đạt 45 test. `ruff check src tests` đạt.

## 2026-11-28 23:16 GMT+07:00 — Tier1 evidence và khóa quy tắc Tier2

- Report:mục25.4, correlation/PCA,geometry,matched ablations,profiles và4 figure pairs.
- Lệnh:OMP4/OPENBLAS1/MKL1 `.venv/bin/python src/analyze_full12_tier1_selection.py`;
  `.venv/bin/python src/lock_full12_tier2_spec.py`;
  MPLCONFIGDIR=/tmp/instacart-selection-mpl
  `.venv/bin/python src/publish_full12_tier2_selection.py`.
- Input/source:Tier1 và pilot artifacts; raw/profile caches kiểm tra hash;
  measurement_manifest.json lưu chữ ký/source và output hashes. Dữ liệu gốc không ghi.
- Tham số/seed:giữ inner IDs/scoring5.000 seed42; PCA inner-fit không whitening;
  all-pairs12.497.500;common-pair đúng thuật toán/k/seed/weights;
  descriptive only,không kiểm định/p-value/multiple testing.
- Output:artifacts/full12_feature_weighting/selection/;docs/plans/full12_tier2_locked_spec.md;
  docs/figures/fig_full12_{intragroup_diagnostics,global_ablation,reference_tradeoffs,prefix_differences}.pdf/.png;
  docs/report.md và docs/execution-log.md.
- Số liệu:25 subsets/175 intra-group partitions/144 ablation pairs/99 profiles;
  measurement201.02s,RSS1.039GiB;
 0 clustering fit mới,5 PCA fits. Adaptive280 canonical,28 reuse,252 new chưa chạy;
 5 slots confirmation,3 đã bind/2 theo quy tắc;max317new trước later reuse.
- Phương pháp:khóa anchor k2 và Pareto/margin0/tie-break trước Tier2;
  primary KMeans/GMM dùng cùng input/weights/k;không tuyên bố k2 tối ưu hoặc equivalence.
  Các quy tắc dựa trên Tier1 là exploratory;không gọi preregistered trước Tier1.
- Phạm vi:chưa fit Tier2/Tier3;không dùng validation/test cho selection này;
  các quyết định/rationale đặt ngoài factual report. QA figure/test cuối ghi bổ sung sau kiểm tra.

## 2026-11-28 23:18 GMT+07:00 — Tier1 evidence và khóa quy tắc Tier2

- Report:mục25.4, correlation/PCA,geometry,matched ablations,profiles và4 figure pairs.
- Lệnh:OMP4/OPENBLAS1/MKL1 `.venv/bin/python src/analyze_full12_tier1_selection.py`;
  `.venv/bin/python src/lock_full12_tier2_spec.py`;
  MPLCONFIGDIR=/tmp/instacart-selection-mpl
  `.venv/bin/python src/publish_full12_tier2_selection.py`.
- Input/source:Tier1 và pilot artifacts; raw/profile caches kiểm tra hash;
  measurement_manifest.json lưu chữ ký/source và output hashes. Dữ liệu gốc không ghi.
- Tham số/seed:giữ inner IDs/scoring5.000 seed42; PCA inner-fit không whitening;
  all-pairs12.497.500;common-pair đúng thuật toán/k/seed/weights;
  descriptive only,không kiểm định/p-value/multiple testing.
- Output:artifacts/full12_feature_weighting/selection/;docs/plans/full12_tier2_locked_spec.md;
  docs/figures/fig_full12_{intragroup_diagnostics,global_ablation,reference_tradeoffs,prefix_differences}.pdf/.png;
  docs/report.md và docs/execution-log.md.
- Số liệu:25 subsets/175 intra-group partitions/144 ablation pairs/99 profiles;
  measurement201.02s,RSS1.039GiB;
 0 clustering fit mới,5 PCA fits. Adaptive280 canonical,28 reuse,252 new chưa chạy;
 5 slots confirmation,3 đã bind/2 theo quy tắc;max317new trước later reuse.
- Phương pháp:khóa anchor k2 và Pareto/margin0/tie-break trước Tier2;
  primary KMeans/GMM dùng cùng input/weights/k;không tuyên bố k2 tối ưu hoặc equivalence.
  Các quy tắc dựa trên Tier1 là exploratory;không gọi preregistered trước Tier1.
- Phạm vi:chưa fit Tier2/Tier3;không dùng validation/test cho selection này;
  các quyết định/rationale đặt ngoài factual report. QA figure/test cuối ghi bổ sung sau kiểm tra.

## 2026-11-28 23:20 GMT+07:00 — QA specification và hình selection

- Report:mục25.4 giữ số liệu đã công bố; QA các artifact/figure và cấu hình handoff.
- Lệnh:pytest toàn dự án (89 passed,11,71s),Ruff src/tests,compileall src;
  Python kiểm tra canonical keys/reuse và hashes;pdfimages,pdffonts vàPIL.
- Input/source:artifacts/full12_feature_weighting/selection/ và Tier1 manifest.
- Tham số/seed:không sampling/fit mới; nguyên seed42/IDs/geometry pair set.
- Output:selection/handoff_audit.json;4 figure PDF/PNG tái tạo bằng script,
  font TrueType nhúng, width183mm,PNG300dpi;đã xem trực tiếp cả4 preview.
- Kiểm tra:280 unique IDs/keys,28 keys trùng chính xác Tier1,252 new;
 25 geometry/175 intragroup/144 ablation rows và99 model profiles;mọi hash hợp lệ.
 3 fixed slots và2 conditional slots;module rules vàmanifest đã khóa hash.
- Phạm vi:0 K-means/GMM fit mới trong analysis;5 PCA diagnostic fits;
 chưa có thư mục kết quả Tier2,không validation/test. Unit-test fixture độc lập.

<!-- full12-tier2-log:start -->

## 2026-11-29 01:42 GMT+07:00 — Tier2 adaptive, confirmation và resampling

- Report: thêm mục25.5, bảng adaptive/confirmation/resampling và matched algorithm;
  ba figure PDF/PNG.
- Lệnh: `OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
  .venv/bin/python src/run_full12_tier2.py --mode run`;
  `.venv/bin/python src/summarize_full12_tier2.py`.
- Input/source: Tier1 frozen artifacts; `artifacts/customer_style_features.csv`;
  `artifacts/customer_style_profiles.csv`; `artifacts/customer_split.csv`;
  validation IDs/sample đã lưu.
- Tham số/seed: inner42; confirmation42/43/44; resampling sampling42..51, model42;
  shared80% memberships; K-means/GMM theo shortlist binding.
- Output: `artifacts/full12_feature_weighting/tier2/`;
  `docs/figures/fig_full12_tier2_*.pdf/.png`; `docs/report.md`.
- Kết quả:280 adaptive (28 reuse Tier1;252 fit mới),15 confirmation,50 resampling;
  0 test use,0 Tier3.
- Runtime/QA: Tier2 5845.1s; cumulative 7987.2/14400s;
  peak RSS 0.807GiB;
  independent replay345 predictions;
  resume80 jobs,
  zero fit;766 source/checkpoint hashes unchanged.
<!-- full12-tier2-log:end -->

## 2026-11-29 08:45 GMT+07:00 — Re-run Apriori vs FP-Growth benchmark with corrected memory measurement

- Report updated: `docs/report.md` mục 24 (bảng 15 cấu hình, các gạch đầu dòng, caption Figure 26)
- Command/script: `.venv/bin/python src/benchmark_rules.py`
- Input/source: `data/order_products__prior.csv`, `data/orders_prior.csv`, `config/project.toml`
- Parameters/seed: seed 42; mẫu 10.000 / 25.000 / 50.000 / 100.000 / 200.000 đơn `prior`; min_support 1% / 0,5% / 0,2%; top 1.000 sản phẩm; `max_len = 3`; mlxtend 0.25.0; giới hạn bộ nhớ ảo cấp thêm 3.000 MB (`RLIMIT_AS`) và 300 giây mỗi lần chạy; tiến trình con gọi `gc.collect()` và `malloc_trim(0)` trước khi lấy mốc VmRSS
- Output: `docs/rules_benchmark.json`, `docs/figures/fig_rules_benchmark.pdf`/`.png`
- Recorded values: 15 cấu hình; 6/6 lần cùng chạy xong cho cùng tập phổ biến và support; Apriori vượt giới hạn tại 10.000 đơn (0,2%), 50.000 đơn (0,5%), 200.000 đơn (1%); thời gian Apriori / FP-Growth 2,5 – 3,6 lần (1%) và 10,6 – 16,3 lần (0,5%); RAM 8,4 – 13,7 lần (1%) và 46,2 – 51,9 lần (0,5%); FP-Growth lâu nhất 6,73 giây và 241,9 MB (200.000 đơn, 0,2%); RAM FP-Growth ở 1%: 19,3 / 38,2 / 57,2 / 111,5 / 220,1 MB
- Tests: `tests/test_transactions.py` (8 test), `tests/test_association.py` (8 test); `python -m pytest` 32 passed; `ruff check src tests` passed
- Note: lần đo trước (entry 2026-11-27 01:32) bỏ sót bộ nhớ ở mẫu nhỏ vì tiến trình con được fork kế thừa heap đã giải phóng nhưng còn nằm trong RSS của tiến trình cha (ví dụ FP-Growth 25.000 đơn / 1% đo được 12,8 MB, thấp hơn 10.000 đơn); thí nghiệm cấp phát 25 MB trong tiến trình con cho 1,1 MB khi không trim và 25,9 MB khi có `malloc_trim`. Giới hạn 3.000 MB là giới hạn không gian địa chỉ ảo, không phải RSS; dấu x trên Figure 26 là quy ước vị trí. Figure 26 được vẽ lại từ `docs/rules_benchmark.json` bằng hàm `plot()` của script sau khi sửa nhãn giới hạn (không chạy lại khai phá).

## 2026-11-29 08:50 GMT+07:00 — Record full-prior association rule set (v1)

- Report updated: `docs/report.md` thêm mục 25 (bộ luật trên toàn bộ đơn `prior`); đổi mục "File sinh ra" thành mục 26; thêm `src/mine_rules.py` và `artifacts/association/v1/` vào mục 26 và danh sách mục ở đầu report
- Command/script: `.venv/bin/python src/mine_rules.py --out v1` (chạy lúc 2026-11-27 01:19 GMT+07:00 với `config/project.toml` có `top_n = 1000`; số sản phẩm trong luật và số luật theo độ dài vế trái đọc lại từ `rules.csv` bằng pandas, không lưu script)
- Input/source: `data/order_products__prior.csv`, `data/orders_prior.csv`, `data/order_products__train.csv`, `data/orders_train.csv`, `data/products.csv`, `data/aisles.csv`, `data/departments.csv`, `config/project.toml`
- Parameters/seed: FP-Growth; `min_support = 0.001`, `min_confidence = 0.10`, `max_len = 3`, `top_n = 1000` (chọn trên toàn bộ `prior`); không lấy mẫu; seed 42; mlxtend 0.25.0; giữ luật có vế phải 1 sản phẩm và lift > 1
- Output: `artifacts/association/v1/rules.csv`, `products_top.csv`, `eval_validation.csv`, `eval_test.csv`, `run_config.json` (thư mục `artifacts/` không commit)
- Recorded values: 3.214.874 giao dịch; 32.434.489 dòng; 17.515.025 dòng giữ lại; sản phẩm hạng 1.000 có 5.445 đơn; 3.109 tập phổ biến (1.000 / 1.883 / 226); 1.789 luật (vế trái 1 / 2 sản phẩm: 1.243 / 546); 311 sản phẩm khác nhau trong luật, 68 sản phẩm ở vế phải; giỏ đánh giá 65.604 / 65.605; thời gian 11,11 / 3,81 / 130,45 / 0,58 giây
- Tests: `python -m pytest` 32 passed; `ruff check src tests` passed
- Note: ngưỡng `min_support` 0,01 → 0,001 và `min_confidence` 0,20 → 0,10 được đổi trong commit `7de7f6a`; cặp sản phẩm phổ biến nhất chỉ đạt support 1,94% (mục 15) nên ngưỡng 1% gần như không giữ cặp nào. Artifact v1 được tạo bằng phiên bản `src/mine_rules.py` trước khi thêm các trường `n_prior_orders`, `top_n_selected_on`, `products_top_counts_on` vào `run_config.json`; vì v1 không lấy mẫu nên `n_orders` trong `products_top.csv` (đếm trên toàn bộ `prior`) trùng với số đếm trên tập đơn đã khai phá.

## 2026-11-29 08:52 GMT+07:00 — Re-evaluate recommendations on the full-prior rule set (v1)

- Report updated: `docs/report.md` mục 26 (đánh giá gợi ý; trước là mục 25, đổi số khi gộp `feat/rules`): đổi nguồn từ `association/v0` sang `association/v1`, chép lại toàn bộ hai bảng từ cùng một lần chạy, chênh lệch Hit@5 trên test; đánh số lại "File sinh ra" thành mục 27 và danh sách mục ở đầu report; thêm `src/evaluate_recommendation.py` và `artifacts/association/v1/recommendation/` vào mục 27
- Command/script: `.venv/bin/python src/evaluate_recommendation.py validation --k 5 --metric hit_rate`, sau đó `.venv/bin/python src/evaluate_recommendation.py test` (mặc định `--artifacts artifacts/association/v1`)
- Input/source: `artifacts/association/v1/run_config.json`, `rules.csv`, `products_top.csv`, `eval_validation.csv`, `eval_test.csv`
- Parameters/seed: seed 42 (từ `run_config.json`); k = 5; ẩn một sản phẩm mỗi giỏ có ít nhất hai sản phẩm khác nhau; chọn phương án trên validation theo Hit@5; test chấm phương án đã chọn và độ phổ biến; 1.789 luật trên 3.214.874 đơn `prior`, top 1.000 sản phẩm
- Output: `artifacts/association/v1/recommendation/validation.json`, `test.json`, `cases_validation_seed_42_v1_<sha256>.csv`, `cases_test_seed_42_v1_<sha256>.csv`, `validation_{confidence,lift,popularity}_top5.csv`, `test_{confidence,popularity}_top5.csv` (thư mục `artifacts/` không commit)
- Recorded values: giỏ đánh giá 62.121 (validation) / 62.243 (test); món ẩn thuộc catalog 32.014 (51,53%) / 31.888 (51,23%); validation Hit@5 / Precision@5 / MRR@5 / độ phủ: confidence-first 5,5263 / 1,1053 / 0,031961 / 80,0534, lift-first 4,5798 / 0,9160 / 0,023842 / 80,0534, độ phổ biến 5,1013 / 1,0203 / 0,027799 / 100,0000; phương án chọn: confidence-first; test: confidence-first 5,3837 / 1,0767 / 0,031393 / 80,1423, độ phổ biến 4,9628 / 0,9926 / 0,027148 / 100,0000; chênh lệch Hit@5 trên test 0,4209 điểm phần trăm
- Tests: `tests/test_recommendation.py` (thêm test cho chỉ số theo catalog, độ phủ, các nhánh `ValueError` của `evaluate_cases` (kể cả k ≤ 0) và mọi nhánh kiểm tra của `parse_*`, xóa CSV chi tiết khi đổi k); `python -m pytest` 51 passed; `ruff check src tests` passed
- Note: entry 2026-11-28 23:09 ghi số của `association/v0` (mẫu 200.000 đơn, top 2.000 sản phẩm, 1.771 luật) nhưng cột món ẩn thuộc catalog lại lấy từ v1 và mô tả v0 là top 1.000; mục 26 hiện chỉ dùng số của v1. 30 hình EDA bị tạo lại trong commit `4988f04` được hoàn về bản ở `5595914`. Xóa `models/recommendation.py` (module thừa, import các hàm đã bị xóa).

## 2026-11-29 08:56 GMT+07:00 — Publish Plan01B screening and analysis

- Report: thêm/cập nhật mục25.6 docs/report.md; diễn giải riêng Stage1B trong
  docs/report_new.md. Không sửa kết quả/protocol Tier1/Tier2.
- Lệnh thực thi trong lượt xuất báo cáo: `.venv/bin/python src/publish_plan01b_report.py`.
  Các stage đã có artifact: run_plan01b.py cache/pilot/screen/evaluate; không chạy
  lại chúng trong lượt này. CLI runtime ghi cumulative143.526s.
- Input/source: artifacts/plan01b_history_adjusted/experiment_manifest.json,
  features/, prepared/, runs/, evaluation/, reuse_H1_k*.json và checkpoint Plan01.
- Tham số/seed: K-means k2–8 seed42 W0; inner-fit115476, inner-screen28870,
  scoring5000; C20 cohort35425, prefix5/10/20. Scaler fit inner-fit.
- Output: docs/report.md, docs/report_new.md, docs/execution-log.md;
  artifacts/plan01b_reporting/report_audit.json và comparison_metrics_with_native.csv.
- Kết quả ghi nhận:7 newH2+7 reusedH1; replay14 arrays,0 clustering fits khi
  xuất báo cáo;128 brute-force checks;4861 protected hashes
  verified. H2k2 R0=0.144557,R1=0.167594,history eta²=0.020643.
- Giới hạn: chưa confirmation/official-validation fit, chưa new-model stability,
  không test. peakRSS trong runtime.json chỉ là stage ghi cuối; không báo là
  maximum toàn pipeline. I/O timing riêng:not applicable; figure mới:not applicable.

## 2026-11-29 12:20 GMT+07:00 — Plan02 H2 publication and accounting

- Report updated: `docs/report.md`, section 27 (Plan02 H2/PCA90, tendency and null results; factual metrics and limitations).
- Command/script: `.venv/bin/python src/run_plan02.py report` on publication copy; `PIL` PNG metadata inspection; pandas audit of `null_runs.parquet`, `hopkins.csv`, `resource_log.csv`, `batch_budget.json`, and model payload inventory. No fit command run during publication/accounting update.
- Input/source paths: `artifacts/compact/plan02/inputs/h2_verified_v2/upstream.json`; original results `artifacts/compact/plan02/h2_verified_v2/`; publication `artifacts/compact/plan02/h2_verified_v2_publication2/`; source code `src/instacart_mining/evaluation/plan02_bridge.py`.
- Parameters/seeds: official H2 confirmation k=2 seeds 42/43/44 already recorded; PCA k=2–8 seed42; Hopkins seeds 2000–2029; VAT/iVAT seeds 2100–2102 (n=1500); real k=1–8; Uniform 20×k=1–8; Gaussian 20×k=2–8; metric samples 5000 fit / 2000 evaluation; BLAS threads 1/OpenMP 4.
- Output paths: `artifacts/compact/plan02/h2_verified_v2_publication2/plan02_manifest.json`, `plan03_representation_shortlist.json`, `fit_accounting.json`, `batch_budget.json`, `figures/fig_plan02_main.{pdf,png}`, `figures/fig_plan02_null_gap.{pdf,png}`, `figures/fig_vat_ivat_H2_2100–2102.{pdf,png}`.
- Commit: not available — migrated snapshot.
- Accounting: 14 PCA comparison fits plus 308 clustering fits (8 real + 160 Uniform + 140 Gaussian) = 322 new fits; 0 reused and 0 failed. Payload count 323 includes `models/H2_pca.npz`, the fitted PCA basis/diagnostic artifact, not a clustering model fit. Hopkins 30/30 successful; all 20 replicates per null valid; VAT/iVAT 3/3 runs complete. Publication copy retains source run files; original binding unchanged. `plan02_bridge.py` hash differs from the original run binding; old source bytes are unavailable in this migrated snapshot, so no byte-level diff could be reconstructed. The module is outside the Plan02 numerical fit/scoring path. No clustering refit was performed.

## 2026-11-29 12:24 GMT+07:00 — Plan02 publication accounting audit

- Report updated: `docs/report.md`, section 27, with payload classification and audit sidecar.
- Command/script: `.venv/bin/python -c` audit of `models/*.npz`, `null_runs.parquet`, `hopkins.csv`, `fit_accounting.json`, `batch_budget.json`; no fits or scoring runs.
- Input/source paths: original run `artifacts/compact/plan02/h2_verified_v2/`; publication `artifacts/compact/plan02/h2_verified_v2_publication2/`.
- Parameters/seed: not applicable; counts verified against recorded experiment settings (Hopkins 2000–2029; VAT/iVAT 2100–2102; U/G 20 replicates).
- Output path: `artifacts/compact/plan02/h2_verified_v2_publication2/publication_accounting_audit.json`.
- Summary: 323 NPZs = 14 PCA comparison payloads + 308 real/null clustering payloads + 1 `H2_pca.npz` PCA basis; 322 new clustering fits in accounting (PCA comparison fits outside clustering count), 0 reused, 0 failed; 308/308 real/null outcomes complete; Hopkins 30/30 successful; VAT/iVAT 3/3 recorded complete.
- Provenance: source-run binding SHA256 `2d0fd864f6564b4bf15803d463c85fa75327d74a27325aed0ea75b3054d2e2ad`; publication manifest SHA256 `cda73285707b7138611288f82458c1d0e227555da4c689ef011837812a43ccad`. Original binding left unchanged. Commit: not available — migrated snapshot.

## 2026-11-29 12:34 GMT+07:00 — Plan03A production preflight

Report updated: section28. Commands: import_plan02_publication.py; prepare_plan03a.py --pilot; pytest -q; ruff check src tests. Inputs: Plan02 publication2 shortlist, Plan01B raw feature table and native matrices. Parameters: H2 frozen preprocessing, seed42,k2; K-means protocol and GMM full n_init5. Output: artifacts/single/plan03a/bound and run; docs/plan03/. Two pilot fits,33 remaining; fit0.314/3.387s, both converged; full regression277 passed. No test access. Figures: not applicable.

## 2026-11-29 12:45 GMT+07:00 — Plan03B H2 model grid and shortlist

- Report updated: `docs/report.md`, section 28 (Plan03B H2 grid, selected metrics, selection and limitations).
- Commands/scripts: `src/run_plan03.py` non-approve frozen-manifest check; approved grid command with `--approve-batch`; same resume command while checkpoints completed; approved shortlist command using `selection.json`. Environment for each: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. No Plan04 command.
- Inputs/source: `artifacts/single/plan03a/bound/upstream.json`; `artifacts/single/plan03a/run/plan03_execution_manifest.json`; frozen H2 feature/scaler artifacts and fixed metric sample bound by the manifest.
- Parameters/seeds: H2 W0 ordered9; train 144346, validation 30931, metric sample 5000; K-means/GMM k=2–8, seed42; GMM covariance spherical/diag/tied/full. No test access.
- Outputs: `algorithm_grid.parquet`, `runs/*.joblib`, train/validation label parquet files, `resource_log.csv`, `gmm_covariance_diagnostics.csv`, `gmm_posterior_summary.csv`, `kmeans_centroid_margins.parquet`, `silhouette_by_cluster.csv`, `silhouette_samples.parquet`, `nearest_other_cluster.csv`, `conditional_history_profiles.csv`, `feature_discrimination.csv`, `summary.md`, `plan04_model_shortlist.json` under `artifacts/single/plan03a/run/`.
- Summary: 35/35 complete and converged, no warnings; 2 compatible pilot checkpoints reused, 33 new fits; 0 failed. Selection: K-means k=2 and GMM tied k=2. Selected H2 Silhouette 0.20627 and 0.27176; history η² 0.02089 and 0.02278 respectively. GMM train AIC/BIC 2859031/2859663 and validation log likelihood −9.89408. GMM validation cluster sizes 27279/3652.
- Commit: not available — migrated snapshot. Plan02 bridge historic source bytes remain unavailable; Plan03 preflight binding/replay and hash checks passed. No Plan04/test run.

## 2026-11-29 12:58 GMT+07:00 — Chuẩn hóa báo cáo phần3 Plan03

Report updated: report.md mục29 (đổi số mục trùng28), report_new.md phần3. Command: .venv/bin/python /tmp/update_report3.py; đọc CSV diagnostics bằng pandas, không fit lại. Input: artifacts/single/plan03a/run/algorithm_grid.parquet, silhouette_by_cluster.csv, gmm_posterior_summary.csv và plan04_model_shortlist.json. Parameters/seed: kết quả grid seed42 đã lưu; tính negative fraction gộp theo n của cùng H2 sample5000. Output: docs/report.md, docs/report_new.md. Summary: sửa K-means negative share toàn mẫu từ24.58% thành8.48%; GMM5.90%; giữ24.58% là cluster0. Chuẩn hóa bảng hai ứng viên, giới hạn và quyết định Plan04; không thêm model fit/test. Figures: not applicable.

## 2026-11-29 13:39 GMT+07:00 — Plan04A history cache and preflight

Report section30; commands prepare_plan04_history.py, prepare_plan04a.py, pytest and Ruff. Sources: data/orders.csv, data/order_products__prior.csv (prior C20 validation only), Plan03 bound input and shortlist, H2 confirmation43/44. Parameters: prefix5/10/20/full, raw audit20 users seed4200, fixed H2, no new fit. Output artifacts/single/plan04a and docs/plan04. Cache7608 users,86.67s; exact formula precision restored;12 remaining fits after2 confirmation reuse. Figures not applicable.

## 2026-11-29 13:45 GMT+07:00 — Plan04B H2 stability

- Report updated: `docs/report.md`, section 29 (initialization, resampling, history stability, resource accounting, and limitations).
- Commands/scripts: `src/run_plan04.py` non-approve frozen hash/dependency check; approved `--execute-approved-batch` stability run. Environment: `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1`. No history construction, importer, pilot, or Plan05 run.
- Inputs/source: `artifacts/single/plan03a/bound/upstream.json`; `artifacts/single/plan03a/run/plan04_model_shortlist.json`; `artifacts/single/plan04a/history/manifest.json`; `artifacts/single/plan04a/run/plan04_execution_manifest.json`.
- Parameters/seeds: KM k2 and GMM tied k2; initialization42/43/44; shared 80% resampling seeds4100–4104; C20 history cohort n=7608 at prefix5/10/20/full; fixed validation metric sample5000; no test access.
- Outputs: `artifacts/single/plan04a/run/initialization_stability.csv`, `pairwise_stability.csv`, `resampling_stability.csv`, `history_stability.csv`, `history_transitions.csv`, `resample_ids.parquet`, `history_predictions.parquet`, `resource_log.csv`, `plan04_manifest.json`, `summary.md`, `plan05_finalist_shortlist.json`.
- Summary: 12 new fits (2 GMM initialization +10 resampling); 2 K-means initialization checkpoints reused; seed42 estimators reused as references for both models; 0 history fits. All requested outputs completed; both models converged with 2 clusters and no recorded warnings. Plan05 shortlist state `pending_review`; no model final lock.
- Resource: available RAM at launch ~7.69 GB; disk free ~55.4 GB. Preflight peak RSS 742196 KiB; run resource log has fit/predict/score durations but no sampled peak RSS. Recorded fit duration totals: K-means 2.04 s, GMM tied 23.17 s.
- Commit: not available — migrated snapshot. No test access and no Plan05 execution.

## 2026-11-29 13:50 GMT+07:00 — Plan04 history review and approved Plan05 handoff

Report: report.md31/31.1/31.2 (fix duplicate29), report_new.md history analysis. Command: .venv/bin/python src/publish_plan04_history_review.py; pandas CSV/prediction consistency and retention/Jaccard assertions. Inputs: artifacts/single/plan04a/run/history_stability.csv, history_transitions.csv, history_predictions.parquet and completed Plan04 manifest. Parameters: same7608 C20 IDs, prefixes5/10/20 vs full; no fit, seed not applicable (persisted seed42 labels). Outputs: report files; approved plan05_finalist_shortlist.json, pending_review snapshot, docs/plan05/PLAN05_OFFICIAL_HANDOFF.md. Summary: GMM minority425/7608; prefix5 retention85.41%,Jaccard0.32039; added all ARI/NMI/transitions/cohort proportions. Explicit project-owner approval of exactly2 candidates via complete/approved contract. No final lock/test. Figures: not applicable.

## 2026-11-29 13:52 GMT+07:00 — Plan05 validation split gate blocked

- Report updated: `docs/report.md`, section 30 (no metrics; validation blocked before scoring).
- Commands/scripts: `.venv/bin/python src/run_plan05.py --help`; `src/run_plan05.py prepare-inputs` with split `validation`, chunksize 1,000,000; read-only audit of the resulting authorized-order metadata. No Plan05 preflight, prediction, scoring, or lock command was run.
- Sources: authorized IDs from `artifacts/single/plan03a/bound/validation.parquet`; source tables `data/orders.csv`, `data/order_products__prior.csv`, `data/order_products__train.csv`, `data/products.csv`; official approved shortlist remains `artifacts/single/plan04a/run/plan05_finalist_shortlist.json` (SHA256 `339d08e6bff235e771a87dd91d44c2f437341d4763a385592a350fdc2838be6c`).
- Parameters/seed: split=validation; chunksize=1,000,000; no model/bootstrap runs.
- Output: partial, unauthorised-for-Plan05-use scoped preparation at `artifacts/single/plan05/h2_business_validation/inputs/scoped_validation/`; blocker record at `artifacts/single/plan05/h2_business_validation/BLOCKED.md`.
- Summary: the scoped ID join exposed original `eval_set=test` partition metadata among IDs presented as Plan03 validation. The source adapter filtered final-item rows to `eval_set=train`; no held-out test item rows/outcomes were read. Because test metadata was accessed, execution stopped before manifest creation and model scoring. No final lock or test evaluation.
- Commit: not available — migrated snapshot.

## 2026-11-29 14:02 GMT+07:00 — Plan05 source blocker correction

Report: source-blocker paragraph and analysis corrected. Command: .venv/bin/python /tmp/resolve_p5.py (pandas ID-only join). Inputs: artifacts/customer_split.csv, artifacts/single/plan03a/bound/validation.parquet user_id only. Parameters/seed: not applicable. Output: artifacts/single/plan05/validation_source_resolution, corrected BLOCKED.md with original snapshot. Result:30931 validation IDs,0 research-test overlap. Original eval_set=test is not research-test membership. Earlier log conclusion is superseded. No outcome inspection, prediction,fit,final lock or test. Figures:not applicable.

## 2026-11-29 14:20 GMT+07:00 — Plan05 authorized validation and publication

- Report updated: `docs/report.md`, section32; interpretation and validation-only model recommendation added to `docs/report_new.md`.
- Commands: scoped preparation used `.venv/bin/python src/run_plan05.py prepare-inputs --ids artifacts/single/plan05/validation_source_resolution/authorized_validation_ids.csv --orders data/orders.csv --prior-items data/order_products__prior.csv --final-items data/order_products__train.csv --products data/products.csv --output artifacts/single/plan05/h2_business_validation_v2/inputs/scoped_validation --split validation --chunksize 100000`; preflight used `.venv/bin/python src/run_plan05.py preflight --manifest artifacts/single/plan05/h2_business_validation_v2/experiment.json`; approved scoring used `.venv/bin/python src/run_plan05.py validation --manifest artifacts/single/plan05/h2_business_validation_v2/experiment.json --output artifacts/single/plan05/h2_business_validation_v2/validation_final --execute-approved-batch`; the earlier pre-CI scoring pass used the same manifest and output `.../validation`; publication used `.venv/bin/python src/run_plan05.py report --output artifacts/single/plan05/h2_business_validation_v2/validation_final`; figure command was `.venv/bin/python src/plot_plan05_validation.py --pairwise artifacts/single/plan05/h2_business_validation_v2/validation_final/future_pairwise.csv --output-dir docs/figures --model-id 7160953fa21a872f5bd7fd01c002308f73c335adb406ea7a3cd8b8f139575bd7`; tests were `.venv/bin/python -m pytest tests/test_plan05_runner.py tests/test_plan05_publication.py tests/test_plan05_outcomes.py -q` and `.venv/bin/python -m pytest tests/test_plan05_*.py -q`; lint was `.venv/bin/python -m ruff check src tests`. All scoring commands used OMP=1, OpenBLAS=1, MKL=1.
- Inputs: resolution and authorized-ID files under `artifacts/single/plan05/validation_source_resolution/`; Plan03 upstream `artifacts/single/plan03a/bound/upstream.json`; approved Plan04 shortlist `artifacts/single/plan04a/run/plan05_finalist_shortlist.json`; frozen train/validation/sample tables and K-means/GMM checkpoints; raw validation profiles; local orders, prior items, released train final items and product metadata.
- Protocol: native H2 W0 ordered9; three frozen `log1p` transformations; official train-fitted StandardScaler; validation profiles n=30,931; observed released basket outcome cohort n=19,637; 5,000 fixed metric IDs; 500 paired-user bootstrap resamples, seed5100; no fit/refit/test access. Original `eval_set=test` rows for authorized validation IDs represented unavailable final baskets and were excluded from outcome calculations.
- Hashes/gates: upstream SHA256 `35e4afcc67c8636b913a4c728688d8fbf19992567bec8707ed639dfa02a5d68c`; shortlist SHA256 `339d08e6bff235e771a87dd91d44c2f437341d4763a385592a350fdc2838be6c`; resolution source hashes matched the bound validation table and customer split; authorized ID payload SHA256 `030337ebc31f02a40f907f874bfd877510443d7516178c0e96617ac239acd8ec`. Preflight READY_TO_RUN, two models, zero required fits, test_accessed=false.
- Outputs: experiment `artifacts/single/plan05/h2_business_validation_v2/experiment.json`; scoped inputs `.../inputs/scoped_validation/`; canonical validation output `.../validation_final/`; profile figures and full saved outcome/conditional tables in that directory; report figure `docs/figures/fig_plan05_future_by_history.{pdf,png}`; pending model recommendation and lock record in `.../validation_final/`.
- Implementation: the `single_h2` dependency contract no longer requires a finalist flagged as baseline. Plan05 now emits native-H2 metric names and does not calculate or label H2 as historical R0. Outcome summaries include paired-user bootstrap intervals for cluster contrasts within each prior-order cohort. Provenance hashes include the resolution, authorized ID list, and scoped-input manifest. Upstream Plan03/Plan04 artifacts were not modified.
- Results: 30,931/30,931 profiles; 19,637 eligible observed baskets and 11,294 unavailable outcomes; zero missing released train baskets, duplicate product lines within baskets or reordered-flag mismatches. Scoped input rows: 515,076 orders, 4,888,768 prior item lines, 209,286 observed final item lines, 44,534 product records and 30,931 prior-share rows. Frozen predictions verified against saved validation labels for both models. New fits=0; two checkpoint/model reuses. Final scoring calls recorded 11.08s and 10.42s per finalist; max process RSS 1,055,976 KiB; end-to-end second call ~35s. The earlier pre-CI scoring output is retained separately and superseded by `validation_final/`. Native H2 Silhouette 0.20627 (K-means) / 0.27176 (GMM); all primary outcome contrasts and their CIs are in report.md and full conditional data in CSV.
- Verification: targeted runner/publication/outcome tests 46 passed; complete Plan05 test set 65 passed; `ruff check src tests` passed. Visual QA checked nonempty PDF/PNG outputs and all four panels, axes, units, cohort supports and CIs. No test or final lock.
- Commit: not available — migrated snapshot.

## 2026-11-29 17:36 GMT+07:00 — Final model lock and held-out test

Report: report.md33, final Vietnamese analysis report_new.md. Commands: run_final_stage.py source-lock/prepare/evaluation-lock/evaluate; publish_final_research.py; test_final_stage_gate.py and Plan05 tests (70 passed), Ruff/compileall. Inputs: frozen official GMM tied2 seed42, H2 raw prior test history, customer_split.csv and released final baskets scoped to research test after owner-approved source gate. Parameters: metric sample5000 seed5400; bootstrap500 customer draws seed5100, same cohorts/contrast/outcomes. Output: artifacts/single/final_stage_v1, official source/evaluation locks, preserved validation-binding extension, test_results, inference_bundle, comparison CSVs. Test30932; observed19610,missing11322; Silhouette0.266894,DB1.640405,history eta2=0.025552; sizes27256/3676. New clustering/scaler/PCA fits0. Demo QA100 validation predictions/posteriors and3 raw histories match; visualization sample2000 validation,seeds6100/6101. Figures: existing profile figures generated by Plan05 script, no manual edits.

## 2026-12-02 06:22 GMT+07:00 — Khôi phục mục luật kết hợp bị mất khi merge nhánh transfer

- Report updated: `docs/report.md` thêm lại mục 34 (so sánh Apriori và FP-Growth), 35 (bộ luật kết hợp trên toàn bộ đơn `prior`) và 36 (đánh giá gợi ý mua kèm), lấy nguyên văn từ mục 24–26 ở commit `b9a1129`; thêm ba mục vào danh sách đầu report và 7 dòng vào bảng "File sinh ra" (mục 26); đổi "Figure 26" thành "Hình 40" và tham chiếu "mục 25" thành "mục 35" vì số mục 24–33 và Hình 26–39 đã được dùng; ba mục mới tách thành danh sách riêng ở đầu report để hiển thị đúng số 34–36; khôi phục câu mở đầu report theo `b9a1129`
- Command/script: not applicable (không chạy lại thí nghiệm; chép từ `git show b9a1129:docs/report.md` và `git show b9a1129:docs/execution-log.md`)
- Input/source: `docs/report.md` và `docs/execution-log.md` tại commit `b9a1129` (`feat/rules`)
- Parameters/seed: not applicable
- Output: `docs/report.md`, `docs/execution-log.md`
- Recorded values: không đổi số liệu; giữ nguyên bảng mục 34–36
- Tests: not applicable
- Note: merge `73012d0` lấy nguyên bản `docs/report.md` và `docs/execution-log.md` của `transfer/new-machine-20261130`, làm mất mục 24–26 và 5 entry log ngày 2026-11-27 01:32, 2026-11-28 23:09, 2026-11-29 08:45, 08:50, 08:52; 5 entry này được chèn lại đúng thứ tự thời gian. Bỏ ba dòng marker xung đột (`<<<<<<< Updated upstream`, `=======`, `>>>>>>> Stashed changes`) trong log; hai phía là các entry khác ngày nên giữ cả hai.
