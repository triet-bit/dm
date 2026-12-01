# Chọn feature cho phân khúc khách hàng Instacart

**Hướng B đã chốt: phong cách mua sắm; cache tiền xử lý và so sánh hữu hạn 37 lượt fit**

Ngày cập nhật: 28/11/2026. Đơn vị phân tích: một khách hàng. Nguồn hành vi: lịch sử `prior`.

**Đã chốt:** hướng B, các đặc trưng theo năm khía cạnh ở mục 3; bộ 12 scalar chung cho so sánh chính; tiền xử lý cố định; hai ablation độc lập và tổng 37 lượt fit. Bảng feature prior và EDA đã hoàn thành. Kết quả thực nghiệm được ghi tại `docs/report.md`; không dùng test để chọn cấu hình.

**Vai trò đã chốt:** 12 biến tóm tắt là candidate clustering; hai vector `order_hour_share_h` (24 cột) và `order_dow_share_j` (7 cột) **chỉ dùng profiling**. Vẫn tính/lưu các tỷ lệ một lần, nhưng không đưa 31 cột này vào lựa chọn hoặc fit đầu vào K-means/GMM.

**Định nghĩa mục tiêu:** phong cách mua sắm là cách khách tổ chức việc mua hàng trong lịch sử `prior`, xét đúng năm khía cạnh: nhịp mua; quy mô; đa dạng; lặp lại; thời điểm và lịch đặt hàng. Các feature mô tả hành vi quan sát được, chưa xác định nguyên nhân hay tính cách khách hàng. Nhóm cơ cấu/mức tập trung ngành hàng được để lại cho giai đoạn sau, ngoài phạm vi tính và thử nghiệm hiện tại.

## 1. Khi nào chốt clustering feature và profiling feature?

Một biến không có vai trò cố định từ đầu. Vai trò của nó phụ thuộc khái niệm phân khúc và pipeline cuối.

- **Clustering feature:** tham gia tạo biểu diễn đầu vào và định nghĩa độ giống nhau giữa khách; có thể làm thay đổi nhãn cụm.
- **Profiling-only feature:** dùng mô tả cụm sau khi gán nhãn; không tham gia tạo cụm.
- **Clustering feature vẫn được dùng để profiling.** Biến không được chọn làm đầu vào có thể giữ để profiling, hoặc loại nếu chất lượng đo không phù hợp.

### Ba mốc quyết định

| Mốc | Cần chốt | Chưa chốt |
|---|---|---|
| Hiện tại | Năm khía cạnh; 12 scalar, tiền xử lý và ma trận 37 lượt | Kết quả so sánh thuật toán và tác động hai ablation |
| Sau thực nghiệm validation | Cấu hình đại diện theo giao thức; profile và độ nhạy khởi tạo | Chưa đánh giá test |
| Đánh giá cuối | Pipeline đã khóa và giới hạn nghiên cứu | Không tiếp tục chọn lại bằng kết quả test |

### Điều kiện để giữ một candidate làm đầu vào

1. Phù hợp khía cạnh khách hàng mà mục tiêu yêu cầu phân biệt.
2. Có công thức, đơn vị, mẫu số và nguồn `prior` rõ ràng; được đo đủ tin cậy.
3. Có thông tin hữu ích; các liên hệ với feature cũ và độ dài lịch sử được trình bày.
4. Tạo phân hoạch có độ ổn định và đánh đổi phù hợp trên validation của cả hai thuật toán.

Không dùng riêng một ngưỡng tương quan, Silhouette, ARI hay hình PCA để tự động chọn biến. Biến không khác giữa các cụm cũ vẫn có thể bổ sung khía cạnh baseline chưa phân chia.

**Hai quyết định khác nhau:** đóng danh sách cần tính giúp tránh lặp lại bước tổng hợp dữ liệu gốc; chọn tập con để clustering chỉ đổi cấu hình đọc cột. Thay tập con vẫn cần fit lại mô hình. `n_orders` được lưu làm bối cảnh; không mặc định bắt buộc dùng làm đầu vào.

<!-- pagebreak -->

## 2. Cần trực quan gì trước khi quyết định?

Thứ tự xem nên đi từ chất lượng đo, thông tin bổ sung đến tác động lên phân hoạch.

| Trực quan | Cần thể hiện | Câu hỏi được hỗ trợ |
|---|---|---|
| Histogram hoặc ECDF | Một giá trị mỗi khách; mức 0/1, giá trị trần; xem thêm theo số đơn hoặc số gap hợp lệ | Candidate có biến thiên giữa khách? Hồ sơ ít quan sát ảnh hưởng thế nào? |
| Spearman và hexbin theo cặp | Candidate với bốn biến cũ và `n_orders`; đặc biệt `gap_iqr` với `mean_gap`, `basket_iqr` với `mean_basket` | Candidate bổ sung độ đều hay chủ yếu đi cùng mức trung bình/quy mô? |
| Scree plot và PCA loading | PCA fit trên train, trên bộ biểu diễn đã chốt | Các trục biến thiên chứa những hành vi nào? |
| Profile theo cụm | Median và Q1-Q3 hoặc phân phối, ở đơn vị gốc; input lẫn biến ngoài input; số khách và tỷ trọng | Cụm khác nhau về hành vi gì? Mức chồng lấp có lớn không? |
| Heatmap chuyển cụm | Nhãn baseline sang nhãn bộ mới trên cùng khách validation | Candidate chia/gộp những nhóm khách nào? |
| Đồ thị ổn định và metric | ARI qua các lần fit; Silhouette trong không gian chung; tỷ trọng cụm; GMM thêm hội tụ và posterior | Phân hoạch có tái lập và đánh đổi chấp nhận được không? |

PCA 2D là phép chiếu để quan sát, không phải phép xác nhận số cụm. Candidate không nổi bật trên hai PC đầu chưa có nghĩa là vô ích. Khác biệt rõ trên chính biến vừa thêm cũng chưa phải xác thực độc lập vì thuật toán được fit từ biến đó.

### Dùng K-means và GMM thế nào?

- **EDA làm chung một lần:** công thức, phân phối, tương quan và chất lượng đo không cần tính lại theo thuật toán.
- **Danh sách ngắn được thử trên cả hai:** không loại candidate khỏi GMM chỉ vì nó yếu trên K-means. GMM mô hình hóa thêm covariance [S1].
- **Ablation ban đầu:** giữ cùng `k` trong từng phép so sánh để mô tả ảnh hưởng của feature. Sau đó tìm lại `k` phù hợp cho những bộ triển vọng trên cùng phạm vi khảo sát.
- **Bảng chính:** cùng bộ feature, biểu diễn, scaling/trọng số, khách, split và không gian đánh giá. Chọn bộ chung từ mục tiêu và bằng chứng của cả hai thuật toán.
- **Phân tích bổ sung:** có thể tối ưu feature riêng cho mỗi thuật toán, nhưng đó là so sánh pipeline, chưa tách riêng ảnh hưởng của thuật toán.

Silhouette phụ thuộc khoảng cách trong biểu diễn đưa vào tính [S2]. Khi so nhãn cũ/mới, dùng cùng khách và cùng không gian tham chiếu đã chốt; không kết luận từ hai điểm đo ở hai không gian khác nhau. StandardScaler chuẩn hóa từng cột, chưa tự cân bằng trọng số của các nhóm có số cột khác nhau [S3].

Chỉ đối chiếu BIC/AIC thông thường của GMM khi mô hình hóa cùng biến quan sát, biểu diễn và tập khách tương ứng. Không dùng trực tiếp BIC giữa bộ bốn biến và bộ bảy biến để chọn feature; không dùng nó để xếp hạng với K-means.

<!-- pagebreak -->

## 3. Năm khía cạnh và các đặc trưng liên quan

Mỗi dòng trình bày một đặc trưng hoặc một vector cùng loại. **Mục đích** là tính chất cần đo trong khía cạnh; **hành vi phản ánh** diễn giải cụ thể giá trị đó mô tả việc mua hàng thế nào. Đây là cách tổ chức khái niệm, chưa giả định các khía cạnh độc lập về thống kê.

| Khía cạnh | Đặc trưng liên quan | Mục đích | Hành vi phản ánh |
|---|---|---|---|
| Nhịp mua | `mean_gap` | Đo khoảng cách trung bình giữa các đơn | Giá trị thấp/cao mô tả các lần đặt gần/xa nhau hơn theo khoảng cách được ghi nhận trong prior. |
| Nhịp mua | `gap_iqr` | Đo độ phân tán của khoảng cách, bổ sung độ đều ngoài mean | Hai khách cùng mean có thể có các khoảng chờ ở nửa giữa phân bố ít hoặc nhiều chênh lệch. IQR nhỏ chưa loại trừ khoảng chờ ngoại lệ. |
| Quy mô | `mean_basket` | Đo số sản phẩm trung bình mỗi đơn | Phản ánh khách thường đặt giỏ ít hay nhiều dòng sản phẩm; không đo chi tiêu bằng tiền. |
| Quy mô | `basket_iqr` | Đo độ dao động kích thước giỏ giữa các đơn | Phân biệt giỏ có quy mô tương đối đồng đều với các giỏ có kích thước chênh lệch; đọc cùng mean để xét ảnh hưởng quy mô. |
| Quy mô | `basket_size_trend` | Đo xu hướng quy mô giỏ theo thứ tự đơn | Hệ số dốc dương/âm mô tả giỏ lớn dần/nhỏ dần theo lịch sử đơn; gần 0 thể hiện ít xu hướng tuyến tính. |
| Đa dạng | `distinct_products` | Đo độ phong phú sản phẩm tích lũy đã quan sát | Cho biết khách đã mua bao nhiêu mã sản phẩm khác nhau; số cao có thể đi cùng lịch sử nhiều đơn, chưa tự xác nhận xu hướng khám phá. |
| Lặp lại | `reorder_rate` | Đo mức mua lại sản phẩm trên lịch sử | Tỷ lệ cao nghĩa là nhiều dòng sản phẩm đã từng được khách mua trước đó; không yêu cầu sản phẩm xuất hiện ở đơn ngay trước. |
| Lặp lại | `recent_reorder_rate` | Đo mức mua lại trong cửa sổ gần nhất | Mô tả hành vi lặp lại ở phần cuối lịch sử; đối chiếu với tỷ lệ toàn lịch sử để xem mức lặp lại có khác nhau không. |
| Lặp lại | `basket_jaccard_mean` | Đo độ ổn định thành phần giữa hai giỏ liên tiếp | Giá trị cao/thấp mô tả hai giỏ liền nhau trùng nhiều/ít mã sản phẩm. Khách luân phiên các nhóm hàng cũ có thể có reorder cao nhưng Jaccard thấp. |
| Thời điểm và lịch đặt hàng | `daytime_order_share` | Đo tỷ trọng đặt trong khung giờ 9-16 | Tỷ lệ cao nghĩa là nhiều đơn nằm trong khung 9-16; tỷ lệ thấp nghĩa là nhiều đơn ngoài khung này, không riêng buổi tối. |
| Thời điểm và lịch đặt hàng | `hour_concentration` | Đo mức tập trung vào một giờ | Tỷ lệ cao mô tả khách dồn nhiều đơn vào một giờ; không xác định giờ đó nếu chỉ đọc chỉ số tóm tắt. |
| Thời điểm và lịch đặt hàng | `weekday_concentration` | Đo mức tập trung vào một mã ngày | Tỷ lệ cao mô tả khách dồn nhiều đơn vào một mã ngày; chưa cho biết mã ngày nào. |
| Thời điểm và lịch đặt hàng | `order_hour_share_h` | Chỉ profiling: mô tả phân bố giờ đặt | Vector 24 tỷ lệ xác định khách thường đặt giờ nào, có nhiều khung giờ nổi bật hay rải đều trong ngày. Không tham gia tạo cụm. |
| Thời điểm và lịch đặt hàng | `order_dow_share_j` | Chỉ profiling: mô tả phân bố mã ngày đặt | Vector 7 tỷ lệ xác định khách tập trung vào mã ngày nào hoặc rải đơn giữa các mã ngày; không tự gán mã thành thứ cụ thể. Không tham gia tạo cụm. |

### Biến bối cảnh, ngoài năm khía cạnh

`n_orders`, `n_items` và `n_gap_observations` giúp đọc độ dài lịch sử, mẫu số và lượng thông tin của hồ sơ. Lưu thêm `n_recent_orders` để biết số đơn thực tế trong cửa sổ tối đa 5 đơn. Đây là context, không tự đưa vào clustering. Không tự đồng nhất nhiều đơn với trung thành hay engagement đã được xác thực.

Nhóm thời điểm có hai phần: **theo giờ** gồm `daytime_order_share`, `hour_concentration`, `order_hour_share_h`; **theo mã ngày** gồm `weekday_concentration`, `order_dow_share_j`. Nhịp mua đo khoảng cách giữa các lần đặt; thời điểm đo vị trí của các lần đặt trong ngày và tuần.

Các feature mô tả các mặt của hành vi. “Customer Engagement” vẫn là giả thuyết diễn giải cần kiểm tra, không phải tên đã được xác thực cho toàn bộ bộ biến [P1].

<!-- pagebreak -->

## 4. Công thức độ dao động và thời điểm

Quy ước: `N` là số đơn `prior`; `B_o` là số dòng sản phẩm của đơn; `g_o` là khoảng cách được ghi nhận giữa các đơn, bỏ khoảng trống cấu trúc ở đơn đầu theo pipeline hiện tại.

| Candidate | Công thức dự kiến | Thông tin bổ sung và giới hạn |
|---|---|---|
| `gap_iqr` | `Q3(g) - Q1(g)` | Độ phân tán khoảng cách ở đơn vị ngày; cần đọc cùng `mean_gap` và số gap hợp lệ |
| `basket_iqr` | `Q3(B) - Q1(B)` | Độ phân tán số sản phẩm/đơn; có thể tăng cùng giỏ trung bình |
| `daytime_order_share` | `count(9 <= order_hour_of_day <= 16) / N` | Mức tập trung đặt hàng trong giờ 9-16; không mô tả chi tiết các giờ còn lại |
| `hour_concentration` | `max_h(count(hour = h) / N)` | Mức tập trung vào một giờ; không xác định giờ đó |
| `weekday_concentration` | `max_j(count(order_dow = j) / N)` | Mức tập trung vào một mã ngày; không xác định mã ngày đó |
| `order_hour_share_h` | `count(hour = h) / N`, với `h = 0,...,23` | Phân bố giờ đặt đầy đủ |
| `order_dow_share_j` | `count(order_dow = j) / N`, với `j = 0,...,6` | Cơ cấu lịch đặt theo mã ngày; nhiều cột có ràng buộc tổng bằng 1 |

Các tỷ lệ theo giờ và mã ngày là hai vector riêng, mỗi vector đầy đủ cộng thành 1. Cả hai chỉ dùng profiling, không đưa vào đầu vào clustering. `daytime_order_share`, `hour_concentration` và `weekday_concentration` vẫn là ba candidate tóm tắt thời điểm. Phạm vi hiện tại không tổng hợp tỷ trọng theo ngành hàng.

Bốn feature baseline giữ công thức hiện tại [P3]. Đặc biệt, `reorder_rate` lấy số dòng `reordered = 1` chia tổng dòng thuộc đơn thứ hai trở đi; không đổi mẫu số trong khi so sánh baseline.

<!-- pagebreak -->

## 5. Công thức thành phần giỏ, xu hướng và chất lượng đo

| Feature | Định nghĩa | Đơn vị và điểm cần đọc đúng |
|---|---|---|
| `basket_jaccard_mean` | Với tập sản phẩm S của hai đơn liên tiếp: `J = size(S_t intersect S_(t-1)) / size(S_t union S_(t-1))`; lấy trung bình qua các cặp | Tỷ lệ [0,1]; mỗi cặp giỏ có trọng số bằng nhau. So các đơn liền nhau theo `order_number`, chỉ trong prior |
| `basket_size_trend` | Hệ số dốc hồi quy tuyến tính `B_o = intercept + slope * order_number` trên prior của từng khách | Sản phẩm trên một bước thứ tự đơn; không phải thay đổi theo ngày lịch hay dự báo tương lai |
| `recent_reorder_rate` | Tổng dòng mua lại chia tổng dòng trong tối đa 5 đơn prior gần nhất có `order_number >= 2` | Đã chốt: nếu ít hơn 5 thì dùng toàn bộ đơn đủ điều kiện và lưu `n_recent_orders`. Tỷ lệ [0,1]; không có đơn đủ điều kiện thì báo không xác định, không tự gán 0. |

`n_items` là tổng số dòng sản phẩm prior; `n_gap_observations` là số khoảng cách hợp lệ. Các biến này cùng `n_orders` giúp đọc độ dài và mẫu số của hồ sơ.

### Các điểm phải kiểm tra trước khi fit

- **Hồ sơ ít đơn:** IQR và tỷ lệ có thể thay đổi đáng kể khi chỉ thêm/bớt một vài đơn. Giữ `n_orders` và số gap hợp lệ trong profiling. Chưa đặt ngưỡng loại khách.
- **IQR là độ dao động tuyệt đối:** không mặc định coi nó là độ biến động tương đối đã tách khỏi mean. Nếu đổi sang một tỷ số, phải chốt mẫu số và xử lý mẫu số bằng 0 trước.
- **Khoảng cách trần 30 ngày:** giới hạn thông tin về các khoảng chờ dài; `gap_iqr` không khôi phục được phần bị giới hạn.
- **Vai trò tỷ trọng đầy đủ:** hai vector giờ/ngày chỉ dùng profiling; không đưa vào scaling/PCA đầu vào hoặc fit K-means/GMM. Các tỷ trọng tóm tắt được chọn làm candidate vẫn cần kiểm tra phân phối khi đánh giá mô hình.
- **Ý nghĩa dữ liệu:** giờ đặt đơn không đồng nghĩa giờ nhận hàng; mã ngày 0-6 chưa được tự gán thành thứ cụ thể; dòng sản phẩm không phải doanh thu, giá trị tiền hay số lượng đơn vị đã mua.
- **Độ mới/churn:** dữ liệu hiện tại chưa cung cấp một mốc ngày lịch chung đủ để tự xác định khách nào đã rời bỏ dịch vụ. Chưa đề xuất recency tính từ một “ngày hiện tại” giả định.

Mọi candidate đều dùng lịch sử `prior`. Không dùng sản phẩm của đơn `train` hoặc `test` để tính hồ sơ. Không tự chọn cách imputation, gộp danh mục hoặc loại khách khi chưa chốt quy tắc.

<!-- pagebreak -->

## 6. Thực nghiệm theo hướng B đã chốt

**Câu hỏi nghiên cứu:** các phân hoạch có thể hiện những khác biệt về cách tổ chức mua sắm ngoài một trục mức độ hoạt động hay không? Chỉ khảo sát năm khía cạnh đã chốt; các biến về xu hướng giỏ và lặp lại gần đây bổ sung cách nhìn theo lịch sử.

Hướng này tiếp nối baseline hiện tại và trực tiếp đặt vấn đề các feature đang bỏ sót điều gì. Nó cho phép kết quả thực nghiệm cho thấy dữ liệu chủ yếu có một trục mạnh; không ép thuật toán tạo ra các kiểu khách được đặt tên trước.

Ví dụ để làm rõ mục tiêu, **không phải các cụm đã quan sát**:

- Hai khách cùng khoảng cách mua trung bình nhưng lịch mua có độ đều khác nhau.
- Hai khách cùng giỏ trung bình nhưng mức dao động giỏ khác nhau.
- Hai khách tương tự về nhịp/quy mô/lặp lại nhưng thường đặt ở các thời điểm khác nhau.
- Hai khách cùng tỷ lệ mua lại nhưng mức trùng sản phẩm giữa các giỏ liên tiếp khác nhau.

### Tính một lần, dùng lại bảng feature

`prior -> bảng feature gốc + schema + split -> biến đổi và StandardScaler fit train -> lưu ba bộ ma trận chuẩn hóa -> fit K-means/GMM từ cache -> đánh giá và profiling`.

Lưu cả giá trị gốc và ma trận float64 sau scaling, thứ tự/tên cột, scaler, IDs/split và hash. Tách 12 scalar khỏi 31 tỷ lệ profiling-only. Tiền xử lý cố định: log1p cho `mean_basket`, `distinct_products`, `basket_iqr`; signed-log1p cho `basket_size_trend`; các biến còn lại giữ gốc trước StandardScaler. Scaler chỉ fit trên toàn train. W=5, không tối ưu lại trọng số hoặc scaler trong vòng này.

### Ma trận chọn cấu hình chính

| Thuật toán | Phạm vi | Seed | Lượt fit |
|---|---|---|---:|
| K-means | k=2-8; k-means++, Lloyd, n_init=10 | 42 | 7 |
| GMM tied | k=2-8; n_init=5 | 42 | 7 |
| GMM full | k=2-8; n_init=5 | 42 | 7 |
| Hai cấu hình đại diện A0 | Giữ k/covariance đã chọn | 43,44 | 4 |
| Hai ablation, cả hai thuật toán | Giữ k/covariance đại diện | 42,43,44 | 12 |
| **Tổng** | Lượt gọi fit ngoài; n_init là khởi tạo bên trong | | **37** |

GMM dùng init_params=kmeans, max_iter=300, tol=1e-3, reg_covar=1e-6. Mỗi thuật toán chọn cấu hình seed42 hội tụ và có Silhouette validation lớn nhất; hòa chính xác ưu tiên k nhỏ hơn rồi tied. Ghi thêm BIC trong cùng biểu diễn GMM, profile và quy mô cụm; không đặt ngưỡng loại cấu hình sau khi xem kết quả. Ma trận này thay các phép đối chiếu F0-F4 và grid cửa sổ được đề xuất trước đó; không chạy nhân thêm các nhánh đó.

<!-- pagebreak -->

### Hai ablation đã được yêu cầu thực hiện

| Ablation | Thay đổi so với bộ 12 biến | Câu hỏi được kiểm tra | Mức ưu tiên |
|---|---|---|---|
| A1 - bỏ diversity tích lũy | Bỏ `distinct_products` | Phân hoạch phụ thuộc vào diversity tích lũy theo lịch sử đến mức nào? | Cao |
| A2 - bỏ hai concentration | Bỏ `hour_concentration`, `weekday_concentration`; giữ `daytime_order_share` | Mức tập trung lịch đặt hàng có đóng góp hữu ích hay chủ yếu gắn với số đơn quan sát? | Cao |

A0 là bộ 12 biến. A1 còn 11; A2 còn 10 và vẫn giữ `distinct_products`. Mỗi ablation so trực tiếp với A0 cùng thuật toán/k/covariance/seed, không loại biến tích lũy. Các biến bị bỏ vẫn có trong profiling.

### Dữ liệu cache và giao thức đánh giá

- `artifacts/style_clustering/prepared/`: CSV chuẩn hóa và NPY riêng cho ba biến thể, theo từng split; scaler.joblib; IDs; metadata và hash.
- Runner chỉ đọc ma trận đã lưu, không gọi log/scaler trong vòng fit. Các cột còn lại giữ đúng giá trị chuẩn hóa của A0 vì StandardScaler tính độc lập từng cột.
- Cùng 5.000 khách validation từ RandomState42 permutation. Main grid: Silhouette trong không gian full12 cố định. A1: A0/A1 so trong common11 không có distinct. A2: A0/A2 so trong common10 không có hai concentration.
- Không dùng chênh lệch Silhouette giữa hai không gian khác nhau để kết luận ablation tốt hơn. Điểm common11/common10 không đo trực tiếp ích lợi trên các trục đã bỏ; đọc cùng profile.
- ARI giữa A0/ablation mô tả mức đổi nhãn; ARI giữa ba seed mô tả độ nhạy khởi tạo, không phải độ ổn định khi lấy lại mẫu khách. Các cặp seed dùng chung lượt fit, không coi là mẫu độc lập để tạo CI/p-value.
- Profile trên toàn validation: median/Q1-Q3, mean, n và tỷ trọng; gồm toàn bộ scalar, context và 31 tỷ lệ giờ/ngày.
- Mức gắn với lịch sử: eta-squared của log1p(n_orders) theo nhãn cụm, là tỷ trọng phương sai giữa cụm; không tự động tối thiểu hóa chỉ số này để chọn mô hình.
- Mỗi lượt lưu model, labels, posterior GMM, Silhouette từng khách trong mẫu, metrics và checksum. Chạy lại tái dùng checkpoint hợp lệ; cache đổi/corrupt thì dừng để kiểm tra.

Điểm dừng: hoàn tất 37 lượt và báo cáo các cấu hình không hội tụ/metric không xác định nếu có. Không mở thêm grid scaler, feature, W hoặc thuật toán theo kết quả. Test chưa được đánh giá trong phạm vi này. Bộ so sánh chính vẫn là A0 chung cho K-means/GMM; hai ablation là chẩn đoán bổ sung, chưa tự đổi thành pipeline chính.

<!-- pagebreak -->

## 7. Tham số còn cần chốt và nguồn tham khảo

### Các quyết định đã khóa cho vòng thực nghiệm hiện tại

1. **Đã chốt cửa sổ gần đây:** tối đa 5 đơn prior có order_number >= 2; ít hơn thì dùng số đơn đủ điều kiện hiện có. Kế hoạch triển khai đề xuất quantile `linear`. Nếu có giá trị thiếu ngoài trường hợp cấu trúc đã biết, thống nhất cách xử lý trước khi fit.
2. **Biểu diễn đầu vào:** 12 scalar trong A0, hai ablation A1/A2; phép biến đổi và StandardScaler như mục 6. Trọng số bằng nhau theo feature sau scaling; không đồng nghĩa năm khía cạnh có tổng trọng số bằng nhau.
3. **Ưu tiên đánh giá:** chọn đại diện bằng Silhouette seed42 hội tụ; trình bày profile, quy mô, ARI và hội tụ để đọc giới hạn. Không dùng test để lựa chọn.
4. **Khởi tạo:** ba seed42,43,44 cho cấu hình đại diện và ablation, fit toàn train. Không lấy mẫu con khách trong vòng này.

Quy trình tiếp theo: chốt tham số tính, xây và lưu bảng feature một lần, EDA candidate, khóa danh sách ngắn các bộ đầu vào, thử trên hai thuật toán, chọn bộ chung bằng validation, khóa pipeline, rồi đánh giá test một lần. Mục tiêu B và danh sách cần tính đã được chốt, không đặt lại thành câu hỏi lựa chọn.

### Phạm vi đã thống nhất

- Dùng dữ liệu cục bộ, không thay đổi CSV gốc.
- Giữ lịch sử `prior`; phân biệt split khách dùng cho clustering với `eval_set` của bộ dữ liệu Instacart.
- Giữ giao thức customer split hiện có; fit phép biến đổi trên train ở giai đoạn chọn cấu hình.
- Bảng so sánh chính dùng cùng bộ biến và biểu diễn cho K-means/GMM. Có thể báo cáo thêm pipeline tối ưu riêng với tên gọi và giới hạn so sánh rõ ràng.
- Hướng B giới hạn ở năm khía cạnh; không tính thêm nhóm ngành hàng. Mức đóng góp của candidate phải được đọc từ kết quả thực chạy trong report, không suy từ tên nhóm hoặc tương quan đơn lẻ.

### Nguồn kỹ thuật

- **[S1]** scikit-learn, Gaussian mixture models: mô hình hóa covariance và gán thành phần. https://scikit-learn.org/stable/modules/mixture.html
- **[S2]** scikit-learn, Silhouette score: định nghĩa dựa trên khoảng cách. https://scikit-learn.org/stable/modules/generated/sklearn.metrics.silhouette_score.html
- **[S3]** scikit-learn, Preprocessing data: chuẩn hóa từng feature. https://scikit-learn.org/stable/modules/preprocessing.html
- **[S4]** scikit-learn, Gaussian Mixture Model Selection: chọn số thành phần và dạng covariance khi mô hình hóa cùng dữ liệu. https://scikit-learn.org/stable/auto_examples/mixture/plot_gmm_selection.html

### Nguồn trong dự án

- **[P1]** `docs/report.md`, mục kiểm tra PCA và phân hoạch bằng ngưỡng PC1; cấu hình và kết quả đã chạy trong `docs/customer_engagement_summary.json`.
- **[P2]** `docs/clustering-plan.md`, mục 4.2-4.4: candidate, trực quan và cách đối chiếu hai thuật toán.
- **[P3]** `src/eda_customers.py`: định nghĩa bốn feature hiện tại và quy tắc chỉ dùng lịch sử `prior`.
- **[P4]** `AGENTS.md`: quy tắc dữ liệu, báo cáo, lấy mẫu và các quyết định cần hỏi trước khi chạy.

Các công thức và ánh xạ khía cạnh mô tả kế hoạch đo cho mục tiêu đã chốt. F0-F4 là thiết kế đối chiếu mở đầu; không phải kết luận thống kê hoặc bộ đầu vào cuối đã được validation chọn.
