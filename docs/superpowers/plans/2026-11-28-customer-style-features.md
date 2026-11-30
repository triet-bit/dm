# Customer Style Feature Cache Implementation Plan

**Cập nhật thực thi 2026-11-28:** Đã xây cache toàn bộ prior; 12 candidate và
31 tỷ lệ profiling lưu riêng, bốn biến baseline khớp sau scaling. Xem
[ledger](2026-11-28-style-measurement-progress.md) cho test, tên module thực tế và
kết quả; [report](../../report.md) cho số liệu. Chưa fit clustering mở rộng.

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans for implementation in the current session. Steps use checkbox (`- [ ]`) syntax for tracking. The original task checklist below is retained; current execution status is recorded in the ledger above.

**Goal:** Tính từ `prior` một lần cho 14 mục đã chọn; tách bảng 12 candidate clustering và bảng 31 tỷ lệ chỉ dùng profiling để dùng lại cho K-means/GMM.

**Architecture:** CLI đọc orders và quét bảng prior-items theo khối; các hàm trong package chỉ nhận dữ liệu và trả kết quả. Dùng bảng thống kê từng đơn để tổng hợp các chỉ số; chia sự kiện sản phẩm theo khách để tính distinct/Jaccard với bộ nhớ có giới hạn. Lưu bảng khách, bảng đơn và metadata; giữ nguyên các artifact baseline hiện tại.

**Tech Stack:** Python 3.11+, pathlib, pandas, NumPy, pytest, Ruff; không cần thêm dependency hoặc GPU.

**Spec:** [how-to-decide-feature.md](../../how-to-decide-feature.md), mục 3-5; mục tiêu B và năm khía cạnh do chủ dự án chốt trong hội thoại.

## Global Constraints

- Một dòng mỗi `user_id`; chỉ dùng lịch sử `prior` trong `data/orders.csv` và `data/order_products__prior.csv`.
- Không thay đổi CSV gốc, không tải dữ liệu, không thêm nhóm ngành hàng.
- Giữ customer split 70/15/15 và seed 42 hiện có; phân biệt split khách với `eval_set` của Instacart.
- CSV lớn dùng `usecols`, `dtype`, `chunksize`. Chỉ CLI thực hiện I/O; hàm xử lý trong package không đọc/ghi file hay in stdout.
- Bảng feature mới lưu trước log/scaling. Khi fit mô hình sau này, phép biến đổi chỉ fit trên train tương ứng.
- `order_hour_share_h` và `order_dow_share_j` chỉ dùng profiling theo quyết định mới của chủ dự án: không đưa vào chọn feature, scaling/PCA đầu vào hay fit K-means/GMM. Ba scalar thời điểm vẫn là candidate.
- Không tự impute, loại khách hoặc đổi missing policy. Gặp dữ liệu không hợp lệ/feature không xác định: ghi nguyên nhân và dừng xuất bản bảng hoàn chỉnh để thống nhất cách xử lý.
- Dùng `Path(__file__)` để xác định root, không phụ thuộc current working directory; type hints và docstring cho hàm public; dòng tối đa 100 ký tự.
- Sau khi triển khai: pytest, `ruff check src tests`, compileall; kết quả thực chạy ghi vào `docs/report.md` và entry tương ứng trong `docs/execution-log.md`.
- Không fit/chọn clustering trong đợt xây feature. Chỉ lập kế hoạch ở lượt hiện tại. Nếu công việc dự kiến vượt 30 phút, hỏi trước khi chạy theo AGENTS.md.

## Review Focus

1. Item của một đơn hoặc một khách bị tách qua nhiều chunk; kết quả phải bất biến với chunk size, partition count và thứ tự dòng nguồn.
2. Sản phẩm đã mua trước đó nhưng không có ở giỏ ngay trước: không được coi `reordered` là giao hai giỏ liên tiếp.
3. Giờ/ngày không xuất hiện phải có tỷ lệ 0; tỷ lệ theo đơn không bị basket size làm tăng trọng số.
4. Lịch sử ngắn, missing ngoài đơn đầu, đơn không có item hoặc cặp order-product trùng: không âm thầm điền/loại để tạo feature hữu hạn.
5. Bốn baseline, float32 của gap, IDs và split phải khớp artifact đã có; file cache thiếu/khác hash không được coi là một lần build thành công.

## 1. Kiểm kê hiện trạng và phạm vi cột

Đã kiểm tra header các CSV trong `artifacts/` và tên các biến trong `src/`, `tests/`:

- `artifacts/customer_clustering_features_scaled.csv` chứa đầy đủ khách với `user_id`, `split` và bốn feature đã chuẩn hóa.
- `src/eda_customers.py::load_prior_profiles` đã có công thức tổng hợp bốn baseline; có thể trả thêm `n_orders`.
- `artifacts/customer_embeddings.csv` có bốn feature gốc nhưng chỉ là mẫu train 5.000 khách theo `docs/customer_embeddings_summary.json`; không dùng nó làm bảng gốc đầy đủ.
- Profile CSV hiện có là thống kê theo cụm, không phải feature của từng khách.
- Chưa thấy tám scalar mới và hai vector thời điểm trong code/artifact hiện tại.

**14 mục không phải 14 cột số:** tổng hợp 43 chỉ số, tách thành **12 scalar là candidate clustering** và **31 cột chỉ dùng profiling** (24 giờ + 7 mã ngày). `user_id`, `split` và các mẫu số/bối cảnh là metadata riêng, không tự đưa vào mô hình. Có thể profiling cả 12 scalar; nhãn profiling-only của 31 tỷ lệ là ràng buộc cố định cho đợt này.

## 2. Công thức và nguồn cho từng mục

Quy ước: N là số đơn prior; B_t là số dòng sản phẩm đơn t; R_t là số dòng có `reordered=1` của đơn đó; g là gap hợp lệ; S_t là tập product_id của đơn. Đơn t được sắp theo `order_number` trong từng khách.

| Mục | Hiện trạng | Cách tính khi tạo bảng mới | Nguồn |
|---|---|---|---|
| `mean_gap` | Đã có baseline | Trung bình gap prior; bỏ đúng khoảng trống cấu trúc ở đơn đầu. Giữ ngữ nghĩa float32 hiện có để đối soát baseline. | orders |
| `gap_iqr` | Chưa có | Q(0,75) - Q(0,25) của gap hợp lệ; đề xuất nội suy `linear`. Không bỏ gap 0 hoặc biến đổi mức trần 30. | orders |
| `mean_basket` | Đã có baseline | Tổng B_t / N; tái xuất giá trị gốc để có cùng bảng đầy đủ. | orders + prior-items |
| `basket_iqr` | Chưa có | Q(0,75) - Q(0,25) của B_t, đề xuất nội suy `linear`. | bảng đơn có B_t |
| `basket_size_trend` | Chưa có | Độ dốc OLS của B_t theo order_number: `sum((x-x_mean)*(B-B_mean)) / sum((x-x_mean)^2)`. | bảng đơn |
| `distinct_products` | Đã có baseline | Số cặp (user_id, product_id) khác nhau của từng khách; không cộng số unique riêng của các chunk. | prior-items nối orders |
| `reorder_rate` | Đã có baseline | `sum(R_t, t>=2) / sum(B_t, t>=2)`; giữ nguyên mẫu số của baseline, không lấy trung bình tỷ lệ từng đơn. | bảng đơn |
| `recent_reorder_rate` | Chưa có | Lấy tối đa W đơn prior gần nhất có order_number >= 2; `sum(R_t) / sum(B_t)` trong cửa sổ đó. Đã chốt W=5; ít hơn 5 thì dùng toàn bộ đơn đủ điều kiện hiện có. | bảng đơn |
| `basket_jaccard_mean` | Chưa có | Với từng cặp liền nhau: I_t = số sản phẩm chung; `J_t = I_t/(B_t+B_(t-1)-I_t)`; trung bình không trọng số qua N-1 cặp. | tập sản phẩm từng đơn |
| `daytime_order_share` | Chưa có | Số đơn có giờ trong [9,16] / N; gồm cả 9 và 16. | orders |
| `hour_concentration` | Chưa có | Giá trị lớn nhất trong vector tỷ lệ 24 giờ. | vector giờ |
| `weekday_concentration` | Chưa có | Giá trị lớn nhất trong vector tỷ lệ 7 mã ngày. | vector mã ngày |
| `order_hour_share_h` | Chưa có; chỉ profiling | Mỗi h=0,...,23: số đơn giờ h / N; xuất `order_hour_share_00` tới `_23`. Không đưa vector vào mô hình. | orders |
| `order_dow_share_j` | Chưa có; chỉ profiling | Mỗi j=0,...,6: số đơn mã ngày j / N; xuất `order_dow_share_0` tới `_6`. Không đưa vector vào mô hình. | orders |

Đề xuất quantile `linear` là lựa chọn kỹ thuật có thể kiểm tra bằng fixture, không phải quyết định chọn feature. [Định nghĩa nội suy của pandas](https://pandas.pydata.org/docs/reference/api/pandas.Series.quantile.html).

### Tham số đã được chủ dự án chốt

- `recent_order_window = 5`: chủ dự án đã đồng ý **tối đa 5 đơn đủ điều kiện gần nhất** trong phản hồi ngày 28/11/2026.
- Đây là giá trị khởi đầu đã thống nhất, chưa được chứng minh là cửa sổ tối ưu hoặc được chọn từ thực nghiệm. Phép kiểm tra độ nhạy đề xuất ở mục 7 cung cấp cơ sở để giải thích hoặc điều chỉnh sau này.
- Lịch sử ngắn: dùng toàn bộ đơn đủ điều kiện nếu ít hơn 5 và lưu `n_recent_orders` để đọc độ bao phủ; quy tắc này đã nằm trong lựa chọn được đồng ý. Nếu không có đơn đủ điều kiện, feature không xác định; không gán 0 hoặc bỏ khách tự động.
- Không cần lấy mẫu dữ liệu cho việc tính feature: sử dụng toàn bộ prior và giữ split đã có. Chưa chọn mức lấy mẫu cho các thí nghiệm độ ổn định sau này.

## 3. Luồng tính và lưu một lần

### Bước A. Đọc và kiểm tra orders

CLI đọc đúng 7 cột trong orders với kiểu dữ liệu gọn; lọc `eval_set == prior`. Kiểm tra order_id duy nhất, user_id/order_number hợp lệ, lịch sử liên tiếp theo thứ tự đơn, hour 0-23, dow 0-6, gap trống đúng tại order_number=1. Sắp theo user_id/order_number. Giữ gap 0 và trần 30.

Tạo lookup order_id -> user_id/order_number để ghép item theo khóa. Không dùng thứ tự file CSV như thứ tự lịch sử. Các vector giờ/ngày được tính trên số đơn, chưa cần đọc bảng sản phẩm.

### Bước B. Quét prior-items đúng một lượt

CLI đọc `order_id`, `product_id`, `reordered`; đề xuất chunk 1.000.000 dòng. Cộng số item và số item reordered theo order_id qua tất cả chunk. Kiểm tra khóa có trong prior, product_id hợp lệ và reordered thuộc {0,1}.

Đồng thời chia bản ghi `(order_id, product_id)` theo `user_id % 64` vào các file tạm. Mỗi khách chỉ thuộc một partition, nhưng không bỏ khách hoặc lấy mẫu. File tạm dùng cặp uint32 8 byte/bản ghi; kiểm tra miền giá trị trước khi chuyển kiểu. Schema của file tạm được khai báo rõ trong CLI.

Đọc từng partition, lấy user/order_number từ lookup, sắp theo `(user_id, product_id, order_number)`:

- Biên cặp `(user_id, product_id)` cho số sản phẩm khác nhau theo khách.
- Hai lần xuất hiện liên tiếp của cùng sản phẩm ở cùng khách với chênh lệch order_number đúng 1 đóng góp một sản phẩm vào I_t của đơn sau.
- Cặp `(order_id, product_id)` trùng, kể cả nằm ở hai chunk khác nhau, là lỗi dữ liệu để báo/dừng; không âm thầm deduplicate vì công thức B_t và tập S_t cần thống nhất.

Cách này không giữ toàn bộ prior-items trong RAM, không so mọi cặp đơn và không dùng `reordered` để thay cho phần giao. Thứ tự dòng nguồn và ranh giới chunk không làm đổi kết quả. Mọi ghi/đọc partition nằm ở CLI; reducer trong package chỉ nhận một khối dữ liệu và trả thống kê.

### Bước C. Tạo bảng từng đơn rồi tổng hợp khách

Gắn B_t, R_t và I_t vào orders; kiểm tra mỗi đơn có ít nhất một item. Giữ B_t ở đơn vị số dòng sản phẩm. Không có phần giao ở một cặp hợp lệ có nghĩa là I_t=0; đơn đầu không có cặp trước nên không tham gia trung bình Jaccard.

Tổng hợp 43 chỉ số trong bộ nhớ, nối theo user_id với split, rồi tách 12 candidate và 31 tỷ lệ profiling-only thành hai bảng. Lưu n_orders, n_items, n_gap_observations và n_recent_orders làm context. Nếu bất kỳ giá trị cần thiết nào không xác định, báo rõ feature/user_count và dừng xuất bản bảng hoàn chỉnh để quyết định xử lý.

### Bước D. Đối soát trước khi công bố

- IDs mới bằng IDs trong bảng baseline; split khớp cả `customer_split.csv` và bảng baseline, không chia lại nếu phát hiện lệch.
- Chạy lại đúng phép biến đổi baseline trên bốn cột gốc mới: log1p chỉ mean_basket/distinct_products, scaler fit train. Đối chiếu CSV baseline round-trip với rtol=0, atol=1e-12; nếu lệch, điều tra dtype/thứ tự/công thức, không tự nới ngưỡng để qua.
- Mỗi vector giờ/ngày có đủ cột kể cả bin không xuất hiện; tỷ lệ thuộc [0,1], tổng mỗi vector bằng 1 trong sai số 1e-12. Hai concentration bằng max vector; daytime bằng tổng giờ 09-16.
- I_t nằm trong [0, min(B_t,B_(t-1))]; Jaccard thuộc [0,1]; IQR không âm; slope hữu hạn và có thể âm; n_gap_observations khớp số gap hợp lệ.
- Kiểm tra chỉ dùng prior, không tính metric/chọn mô hình trên test. Kiểm tra schema trên các hàng có split=test không phải đánh giá clustering.
- Kiểm tra hai tập cột 12/31 không giao nhau; selector đầu vào chỉ nhận cột trong 12 candidate, từ chối cột profiling-only hoặc ID/context. Không dùng tự động toàn bộ cột số làm đầu vào.

### Bước E. Artifact dự kiến

- `artifacts/customer_style_features.csv`: user_id, split, 12 candidate gốc và các mẫu số/bối cảnh. Chỉ chọn đầu vào từ danh sách 12 candidate đã khai báo.
- `artifacts/customer_style_profiles.csv`: user_id, split, 24 tỷ lệ giờ và 7 tỷ lệ mã ngày; ghép với nhãn bằng user_id để profiling, không dùng fit.
- `artifacts/customer_prior_order_features.csv`: order_id, user_id, order_number, dow, hour, gap, basket_size, reordered_items và previous_overlap; giúp kiểm tra công thức và tính lại cửa sổ gần đây mà không quét lại prior-items.
- `artifacts/customer_style_features_schema.json`: thứ tự 12 candidate và 31 cột profiling-only, nhóm năm khía cạnh, role, dtype, đơn vị, công thức, eligibility và các cột chỉ là metadata.
- `artifacts/customer_style_features_manifest.json`: hash input/output/config/code, tham số W/quantile/chunk/partition, phiên bản thư viện, split, kiểm tra chất lượng và thời gian thực đo khi chạy.
- Thống kê QC thực chạy trong `docs/report.md` và lệnh/nguồn/tham số/output trong `docs/execution-log.md`. Chưa có các kết quả mới này ở thời điểm lập kế hoạch.

Ghi artifact qua thư mục tạm, chỉ công bố sau khi kiểm tra đạt; manifest hoàn thành được ghi cuối cùng. Chỉ dùng cache khi tất cả hash/schema/tham số đều khớp; build lỗi không được coi là cache hợp lệ. Giữ nguyên các file baseline; dữ liệu nguồn chỉ đọc. Dọn staging do lượt build tạo ra sau khi công bố thành công.

## 4. Fixture kiểm chứng công thức

Đây là dữ liệu nhân tạo cho test, không phải số liệu Instacart mới chạy.

Khách 101 có ba đơn: tập sản phẩm `{A,B}`, `{A,C}`, `{A}`; B=[2,2,1], R=[0,1,1], gap=[trống,0,10], giờ=[8,10,10], mã ngày=[0,0,1]. Giá trị kỳ vọng:

- mean_gap=5; gap_iqr=5 với linear; mean_basket=5/3; basket_iqr=0,5; basket_size_trend=-0,5; distinct_products=3.
- reorder_rate=2/3. recent với W=1 bằng 1; W=2 bằng 2/3; W=5 nếu dùng lịch sử sẵn có cũng bằng 2/3 với n_recent_orders=2.
- Jaccard hai cặp là 1/3 và 1/2; basket_jaccard_mean=5/12.
- daytime, hour_concentration và weekday_concentration đều 2/3. Vector giờ: 08=1/3, 10=2/3; vector mã ngày: 0=2/3, 1=1/3; các bin khác bằng 0.

Thêm khách 202 cũng mua A trong mọi đơn để kiểm tra không trộn khách; đảo thứ tự dòng và tách một đơn/cùng sản phẩm qua nhiều chunk. Giỏ và gap hằng số phải có IQR=0; slope=0; các giỏ giống nhau phải có Jaccard=1.

## 5. Các task triển khai

### Task 1: Hợp đồng bảng và thống kê theo đơn

**Files:** Create `src/instacart_mining/features/customer_orders.py`, `src/instacart_mining/features/customer.py`; test `tests/test_customer_orders.py`, `tests/test_customer_style_schema.py`.

**Interfaces:** `validate_prior_orders(orders: pd.DataFrame) -> pd.DataFrame`; `aggregate_order_features(order_features: pd.DataFrame, recent_window: int, quantile_interpolation: str) -> pd.DataFrame`; constants `CUSTOMER_STYLE_CLUSTERING_CANDIDATES` (12 tên), `CUSTOMER_STYLE_PROFILING_ONLY` (31 tên), `CUSTOMER_STYLE_ALL_FEATURES` (43 tên). `select_clustering_features(table: pd.DataFrame, selected: list[str]) -> pd.DataFrame` từ chối tên ngoài 12 candidate; schema tách context/ID khỏi hai role này.

- [ ] Viết test fixture mục 4 cho gap, basket, slope, recent, vector, concentration; test loại train/test metadata khỏi lịch sử prior và tỷ lệ theo đơn không bị giỏ lớn tăng trọng số.
- [ ] Chạy test để thấy lỗi do module/hàm chưa có: `.venv/bin/python -m pytest tests/test_customer_orders.py tests/test_customer_style_schema.py -q`.
- [ ] Implement hàm thuần; giữ float32 mean_gap như baseline, tính slope float64; quantile explicit linear; zero cho bin không xuất hiện là đếm 0, không phải imputation.
- [ ] Test gap 0/30, giờ 0/23, ngày 0/6, missing bất thường, lịch sử ngắn và cửa sổ W; không tự fill feature không xác định. Test chính xác 12 candidate, 31 profiling-only và năm nhóm; selector từ chối tỷ lệ giờ/ngày, user_id/split và context.
- [ ] Chạy lại hai test file, kiểm tra output đạt.

### Task 2: Product history và Jaccard đúng qua partition/chunk

**Files:** Create `src/instacart_mining/features/customer_products.py`; test `tests/test_customer_products.py`.

**Interfaces:** `summarize_product_partition(events: pd.DataFrame, prior_orders: pd.DataFrame) -> tuple[pd.Series, pd.Series]` trả distinct theo user_id và intersection theo order_id; `mean_adjacent_basket_jaccard(order_features: pd.DataFrame, intersections: pd.Series) -> pd.Series` trả chỉ số theo user_id. Input events có đúng order_id/product_id của một partition khách; chưa thực hiện I/O.

- [ ] Viết test tính tay distinct=3, Jaccard=5/12; giỏ giống nhau J=1, giỏ không giao J=0; một sản phẩm trở lại sau cách một đơn không tạo giao ở cặp liền nhau.
- [ ] Chạy `.venv/bin/python -m pytest tests/test_customer_products.py -q`, xác nhận fail vì hàm chưa có.
- [ ] Implement reducer sắp theo user/product/order_number; phát hiện duplicate order-product; tính distinct và intersection, sau đó Jaccard từ kích thước giỏ và intersection.
- [ ] Thử đảo thứ tự bằng seed 42, chia chunk nhỏ và chia partition khác nhau; nối kết quả phải không đổi. Test không giao chéo khách, unknown order, duplicate qua ranh giới chunk và không có cặp hợp lệ.
- [ ] Chạy lại test file và các test Task 1.

### Task 3: CLI tổng hợp một lượt, cache và baseline guard

**Files:** Create `src/export_customer_style_features.py`; modify `config/project.toml`; test `tests/test_customer_style_export.py`; complete assembly/schema validation in `features/customer.py`.

**Interfaces:** `assemble_customer_features(order_summary: pd.DataFrame, distinct_products: pd.Series, basket_jaccard: pd.Series, splits: pd.Series) -> pd.DataFrame` trả bảng 12 candidate và context; `assemble_customer_profile_features(order_summary: pd.DataFrame, splits: pd.Series) -> pd.DataFrame` trả 31 tỷ lệ profiling-only. CLI `run_export(root: Path, config: dict) -> dict` thực hiện I/O và trả manifest; `main()` lấy root từ `__file__`.

- [ ] Viết integration test trên thư mục tạm: CSV fixture có dòng item tách chunk, hai bảng 12/31 xuất ra với cùng IDs/split, baseline mock-fixture đúng công thức, split không đổi; test build thiếu W hoặc lỗi input không công bố manifest hoàn thành.
- [ ] Chạy `.venv/bin/python -m pytest tests/test_customer_style_export.py -q`, xác nhận fail trước implement.
- [ ] Thêm config nhóm `[customer_features]` với `recent_order_window=5`, `quantile_interpolation="linear"`, `item_chunksize=1000000`, `user_partitions=64`; không sửa config log/scaler baseline.
- [ ] Implement CLI scan/partition/cache theo mục 3; source hash và input validation; chỉ CLI đọc/ghi; không đọc train-items/test-items; không ghi đè baseline.
- [ ] Integration test từ cwd khác root; thử W đổi làm cache invalid, file output bị sửa làm checksum fail, một order thiếu item làm build dừng và duplicate order-product xuyên chunk bị phát hiện.
- [ ] Chạy lại integration test và toàn bộ test feature.

### Task 4: Chạy dữ liệu thật và bàn giao, sau khi triển khai được yêu cầu

**Files/artifacts:** các output mục 3E; cập nhật `docs/report.md`, `docs/execution-log.md`; đồng bộ phần tham số đã chốt trong `docs/how-to-decide-feature.md` khi cần.

- [ ] Kiểm tra config đúng W=5/quy tắc lịch sử ngắn đã chốt; kiểm tra tài nguyên và dự kiến thời gian trước full run. Không lấy một mẫu phân tích mới thay cho toàn bộ khách.
- [ ] Chạy `.venv/bin/python src/export_customer_style_features.py` sau khi implementation/tests đạt.
- [ ] Xác nhận baseline guard, IDs/split, 12 candidate + 31 profiling-only, miền giá trị, vector sum và cache hash. Nếu khác baseline, điều tra trước khi công bố.
- [ ] Ghi đúng số liệu QC, thời gian, tham số và output thực chạy vào report/log; không thêm diễn giải phân khúc hoặc số liệu chưa chạy.
- [ ] Chạy `.venv/bin/python -m pytest`, `.venv/bin/python -m ruff check src tests`, `.venv/bin/python -m compileall src`.
- [ ] Bàn giao bảng feature gốc và schema cho EDA/chọn cấu hình; chưa fit K-means/GMM mở rộng trong task xây feature.

## 6. Tự rà soát kế hoạch

- Phạm vi: đủ 14 mục, tổng hợp 43 chỉ số nhưng chỉ 12 là candidate clustering; 31 tỷ lệ chỉ profiling. Không có ngành hàng hay candidate mới ngoài danh sách đã chọn.
- Công thức: phân biệt tỷ lệ gộp với trung bình tỷ lệ; Jaccard theo hai đơn liền nhau; slope theo thứ tự đơn; hai vector không mất bin.
- Dữ liệu: chỉ prior, giữ dtype baseline, ghép theo khóa và kiểm tra split; không dùng bảng raw mẫu 5.000 khách làm toàn bộ dữ liệu.
- Kiểm thử: năm rủi ro trong Review Focus có test ở Task 1-3; fixture có kết quả tính tay để kiểm tra giá trị thực.
- Quyết định W=5 và lịch sử ngắn đã được đồng ý. Kế hoạch đã đủ tham số cho bước triển khai feature; lượt hiện tại vẫn chỉ lập kế hoạch, chưa tạo code/artifact feature mới hoặc fit mô hình.

## 7. Cơ sở giải thích cửa sổ 5 đơn: phép kiểm tra độ nhạy đề xuất

Kế hoạch thực nghiệm chi tiết: [Recent Reorder Window Sensitivity](2026-11-28-recent-window-sensitivity.md). Tài liệu đó quy định các cohort, phép đo, cấu hình mô hình, số lượt fit và output; chưa có kết quả thực chạy.

**Trạng thái:** chưa chạy. Không viết “5 cho kết quả tốt nhất” hoặc “5 cân bằng tối ưu” trước khi có kết quả. Nêu đúng đây là cửa sổ khởi đầu; việc đồng ý dùng một tham số không phải bằng chứng thực nghiệm cho tham số đó.

Đề xuất so W trong {3,5,10}, giữ nguyên định nghĩa eligibility và cách lấy tỷ lệ gộp. Có thể kiểm tra thêm W=4,6 để mô tả độ nhạy lân cận nếu lựa chọn cuối là 5. Đây là khảo sát tham số của cùng một feature, không thêm khía cạnh/feature hành vi mới.

| Trực quan đề xuất | Cách tính | Câu hỏi |
|---|---|---|
| Đường độ bao phủ theo W | Tỷ lệ khách có ít nhất W đơn prior đủ điều kiện; kèm phân bố n_recent_orders thực tế | Bao nhiêu khách thực sự được mô tả bằng đủ W đơn? |
| ECDF độ dài cửa sổ theo ngày ghi nhận | Tổng gap giữa đơn đầu và cuối cửa sổ, gồm n_recent_orders-1 khoảng; ghi rõ giới hạn trần 30 của gap | Cùng W đơn kéo dài bao lâu ở các khách khác nhau? |
| ECDF độ khác biệt recent so với toàn lịch sử | abs(recent_reorder_rate_W - reorder_rate); kèm tương quan và mẫu số dòng sản phẩm | Feature gần đây có thông tin khác tỷ lệ toàn lịch sử đến mức nào? |
| Đồ thị chất lượng/độ ổn định phân hoạch | Cùng khách validation, cùng các feature khác và cùng giao thức fit; so cả K-means/GMM | Lựa chọn W có tạo đánh đổi rõ và tái lập ở cả hai thuật toán không? |

Độ bao phủ và ECDF dùng train để khám phá; các cấu hình mô hình được chọn trên validation, không dùng test. Ngoài toàn cohort với quy tắc lịch sử ngắn đã chốt, đối chiếu mô tả trên cùng tập khách có ít nhất 10 đơn đủ điều kiện để cả ba cửa sổ đều đầy đủ. Đây là cohort chẩn đoán, không loại khách khỏi bảng cuối. Với khách có không quá W đơn đủ điều kiện, recent và tỷ lệ toàn lịch sử trùng nhau theo định nghĩa; không xem đó là bằng chứng độc lập về mức ổn định hay tương quan hành vi.

Ghi thêm median/Q1-Q3 số dòng sản phẩm làm mẫu số mỗi cửa sổ. Không tính CI nhị thức bằng cách coi mọi dòng sản phẩm trong cùng đơn/khách là quan sát độc lập. Độ dài theo ngày là tổng gap được mã hóa, chưa phải độ dài ngày lịch chính xác khi có gap chạm trần.

Khi so mô hình, ghi riêng Silhouette trong từng biểu diễn W; để so trên cùng khoảng cách, dùng một không gian tham chiếu đã định trước không phụ thuộc W, chẳng hạn 11 candidate còn lại với scaler fit train. Báo cáo profile và mức thay đổi nhãn cùng ARI qua các lần fit; chưa chốt tỷ lệ lấy mẫu con nên không tự chạy thí nghiệm ổn định. Không chọn W chỉ bằng tối đa Silhouette hoặc ARI. [Tài liệu về giới hạn của clustering stability](https://is.mpg.de/publications/4109).

Chỉ giải thích giữ W=5 từ kết quả nếu nó có độ bao phủ phù hợp, còn thể hiện thông tin gần đây, và đánh đổi chất lượng/độ ổn định đủ thuyết phục so với các lựa chọn đã khảo sát. Nếu các kết quả tương đương, trình bày W=5 là lựa chọn vận hành trong vùng ít nhạy, không gọi là tối ưu duy nhất. Nếu không có cơ sở giữ 5, trình bày kết quả và thống nhất tham số thay thế trước khi khóa pipeline.

Bảng thống kê từng đơn đã được thiết kế để tính lại W=3,5,10 mà không quét lại prior-items. Chỉ bản recent_reorder_rate của W được chọn mới là cột đầu vào cuối. Trực quan và số liệu chỉ được đưa vào report/log sau khi thực chạy.
