# Experimental specification — Full12, Representative Feature Selection & Group Weighting

> Quy tắc adaptive/shortlist hiện hành: [Tier2 locked specification](full12_tier2_locked_spec.md). Đã phân tích Tier1; chưa fit Tier2.

> Cập nhật theo quyết định đã chốt: inner split bắt buộc, prefix reliability 5/10/20, ba tier ngân sách và checkpoint sau pilot. Lượt cập nhật này chỉ sửa specification, chưa chạy pilot hoặc batch.

> Tài liệu độc lập dành cho Codex triển khai trên pipeline customer clustering của Instacart. Đây là thiết kế thực nghiệm đề xuất, không phải kết quả đã chạy. Mọi số liệu mới phải được tính từ artifact/code thực tế, không được tự tạo.

## 1. Mục tiêu và phạm vi

Mục tiêu là kiểm chứng xem 12 đặc trưng hành vi mua hàng hiện có đang chứa thông tin dư thừa hoặc mất cân bằng giữa các khía cạnh hay không, và tìm một cách biểu diễn tối giản nhưng vẫn giữ được thông tin nghiệp vụ cần thiết để phân cụm khách hàng.

**Full12 là baseline duy nhất và chính thức.** Không sử dụng, khôi phục hoặc so sánh với bất kỳ baseline 4 biến nào; không thiết kế thí nghiệm thêm biến từ baseline 4 biến. Tập 12 biến được coi là tập ứng viên ban đầu xây dựng từ EDA. Các biến không được lựa chọn làm input cuối cùng vẫn giữ trong bảng profiling.

Câu hỏi nghiên cứu:

- RQ1: Mỗi khía cạnh có thể được đại diện bởi một feature hay cần nhiều feature bổ sung cho nhau?
- RQ2: Feature nào có tính đại diện cao, feature nào chứa thông tin riêng, feature nào không ổn định khi lịch sử quan sát ngắn?
- RQ3: Sự chênh lệch số feature giữa các nhóm có làm thay đổi đáng kể hình học và phân hoạch không?
- RQ4: Cân bằng trọng số nhóm có hữu ích hơn việc loại feature không? Kết hợp hai phương pháp có tốt hơn không?
- RQ5: Các phân hoạch có giữ được ý nghĩa nghiệp vụ và giảm phụ thuộc không mong muốn vào độ dài lịch sử không?

Giả thuyết chính: mỗi khía cạnh cần được biểu diễn bằng **tập đặc trưng nhỏ nhất có thể nhưng đủ thông tin**, không mặc định đúng một biến mỗi nhóm và không mặc định nhóm nào cũng phải có trọng số ngang nhau.

Phạm vi tài liệu: feature screening, intra-group analysis, global ablation, representative selection, weighting và so sánh biểu diễn. Cluster Tendency, HDBSCAN, chẩn đoán sâu toàn bộ mô hình và final test là giai đoạn tiếp theo; không tự ý mở rộng sang chúng ở lượt triển khai này.

## 2. Baseline chính thức và danh mục 12 feature

| ID | Nhóm hành vi | Feature | Ý nghĩa nghiệp vụ | Transform trước scaler |
|---|---|---|---|---|
| F01 | G1 — Tần suất và tính đều đặn | `mean_gap` | Khoảng cách trung bình giữa hai đơn | Identity |
| F02 | G1 | `gap_iqr` | Biến động của khoảng cách giữa hai đơn | Identity |
| F03 | G2 — Hành vi giỏ hàng | `mean_basket` | Số sản phẩm trung bình mỗi đơn | log1p |
| F04 | G2 | `basket_iqr` | Biến động kích thước giỏ | log1p |
| F05 | G2 | `basket_size_trend` | Xu hướng tăng/giảm kích thước giỏ theo thứ tự đơn | signed_log1p |
| F06 | G3 — Đa dạng sản phẩm | `distinct_products` | Số sản phẩm khác nhau tích lũy trong prior | log1p |
| F07 | G4 — Hành vi mua lại | `reorder_rate` | Tỷ lệ dòng sản phẩm mua lại trên toàn lịch sử hợp lệ | Identity |
| F08 | G4 | `recent_reorder_rate` | Tỷ lệ mua lại trên tối đa W=5 đơn hợp lệ gần nhất | Identity |
| F09 | G4 | `basket_jaccard_mean` | Jaccard trung bình giữa các giỏ liên tiếp | Identity |
| F10 | G5 — Thời điểm mua hàng | `daytime_order_share` | Tỷ lệ đơn đặt từ 9–16 giờ | Identity |
| F11 | G5 | `hour_concentration` | Tỷ lệ đơn tại giờ có nhiều đơn nhất | Identity |
| F12 | G5 | `weekday_concentration` | Tỷ lệ đơn tại mã ngày có nhiều đơn nhất | Identity |

Tất cả 12 feature được StandardScaler sau transform. `signed_log1p(x) = sign(x) * log(1 + abs(x))`. Fit scaler trên tập fit tương ứng, không fit validation hoặc test.

Giữ công thức và quy ước từ pipeline đang có (bao gồm xử lý structural missing ở đơn đầu, gap 0, gap bị cap tại 30, reorder tính trên đơn có order_number >= 2). Kiểm tra chính xác tên cột và định nghĩa trong schema/code. Nếu khác tài liệu này, báo discrepancy trước khi chạy, không silently thay đổi feature.

Lý do giữ Full12: bao phủ tần suất, tính đều đặn, quy mô/biến động/xu hướng giỏ, đa dạng sản phẩm, hành vi mua lại và thời điểm mua. Việc giữ cả 12 ở baseline không phải kết luận rằng cả 12 đều tốt.

Các nhóm trên là **nhóm ngữ nghĩa nghiệp vụ**, không phải các nhóm đã được chứng minh dư thừa thông tin. Ví dụ mean gap và gap IQR khác nhau về mặt ý nghĩa; mean basket và basket trend cũng không thay thế được nhau một cách mặc định.

### 2.1. Context và profiling

- Context: `n_orders`, `n_items`, `n_gap_observations`, `n_recent_orders` (đối chiếu schema). Không đưa vào input clustering, không thêm vào nhóm feature.
- Giữ 24 tỷ lệ giờ và 7 tỷ lệ mã ngày trong bảng profiling riêng.
- Giữ toàn bộ 12 scalar ở đơn vị gốc trong bảng profiling, kể cả các feature không được chọn làm input.
- `n_orders` dùng để chẩn đoán độ dài lịch sử, không tự động coi mọi mối liên hệ với số đơn là nhiễu; tần suất thật có thể liên quan đến số đơn quan sát được.

### 2.2. Kết quả đã có và cần đối soát

Báo cáo hiện tại ghi nhận split theo user_id seed 42: train 144.346, validation 30.931, test 30.932. Có 37 lượt fit đã hội tụ; mẫu tính Silhouette là 5.000 khách validation cố định. Full12 K-means k=3, seed 42 đạt S=0,174151; GMM full k=2 đạt S=0,161696. Hai ablation đã có: bỏ `distinct_products` và bỏ đồng thời hai concentration.

Các Spearman mô tả đã báo cáo trên train:

| Cặp | Spearman |
|---|---:|
| Global reorder – Recent reorder W=5 | 0,9339 |
| Reorder – Jaccard | 0,6805 |
| Mean basket – Basket IQR | 0,6688 |
| Mean gap – Gap IQR | 0,2466 |
| Mean basket – Basket trend | 0,0448 |
| n_orders – Distinct products | 0,6727 |
| n_orders – Hour concentration | -0,6153 |
| n_orders – Weekday concentration | -0,4552 |

Giá trị n_orders–distinct trên train là 0,672660 (làm tròn 0,6727); 0,6698 thuộc validation của lượt trước. Các số liệu nền đã đối soát với artifact khi review; không phải kết quả chạy mới của specification này. Tái sử dụng artifact cũ chỉ khi khớp feature definition, transform, scaler, IDs, split, seed, hyperparameters, metric sample, phiên bản và hash thích hợp. Nếu không khớp, ghi rõ và chạy lại phần cần thiết.

## 3. Chiến lược weighting: cơ sở và cách triển khai

### 3.1. Vấn đề trọng số ngầm

Với feature đã chuẩn hóa z_j, K-means dùng khoảng cách Euclid bình phương:

$$d^2(x,y)=\sum_{j=1}^{12}(z_{xj}-z_{yj})^2.$$

Nếu hai quan sát độc lập được lấy từ cùng phân phối đã chuẩn hóa (phương sai từng feature bằng 1), kỳ vọng của bình phương chênh lệch trên mỗi feature là 2. Vì vậy, đóng góp danh nghĩa vào **kỳ vọng khoảng cách bình phương tổng** tỷ lệ với số feature của nhóm, không cần giả định các feature độc lập với nhau. Đây không phải kỳ vọng tỷ lệ đóng góp của từng cặp, không phải BSS share, cũng không phải feature importance thực nghiệm.

| Nhóm | m_G | Tỷ trọng danh nghĩa W0 |
|---|---:|---:|
| G1 | 2 | 16,67% |
| G2 | 3 | 25,00% |
| G3 | 1 | 8,33% |
| G4 | 3 | 25,00% |
| G5 | 3 | 25,00% |

Có hai vấn đề khác nhau: (i) group imbalance do số chiều khác nhau; (ii) redundancy do nhiều feature mang thông tin liên quan, kể cả giữa các nhóm. Group weighting xử lý (i), không tự động giải quyết (ii).

### 3.2. Công thức tổng quát

Với feature j thuộc nhóm G gồm m_G feature đang được tính theo chính sách trọng số, nhân cột đã chuẩn hóa với:

$$w_j=m_G^{-\alpha/2},\qquad z'_j=w_jz_j.$$

Khi đó:

$$d_\alpha^2(x,y)=\sum_G m_G^{-\alpha}\sum_{j\in G}(z_{xj}-z_{yj})^2.$$

Tổng đóng góp phương sai danh nghĩa của một nhóm tỷ lệ với $m_G^{1-\alpha}$. Tỷ trọng danh nghĩa nhóm là $m_G^{1-\alpha}/\sum_H m_H^{1-\alpha}$.

| Weight ID | alpha | Ý nghĩa |
|---|---:|---|
| W0 | 0 | Equal feature weighting: mỗi feature hệ số 1 |
| W1 | 0,25 | Cân bằng nhóm nhẹ |
| W2 | 0,50 | Cân bằng nhóm một phần |
| W3 | 0,75 | Cân bằng nhóm mạnh |
| W4 | 1 | Equal group weighting: mỗi nhóm đóng góp danh nghĩa ngang nhau |

Với W4, hệ số G1 = 1/sqrt(2) = 0,7071; G2/G4/G5 = 1/sqrt(3) = 0,5774; G3 = 1. Tỷ trọng danh nghĩa của từng nhóm = 20% khi cả năm nhóm đều có mặt.

Ví dụ: nếu một cặp khách chênh 1 độ lệch chuẩn ở cả ba feature mua lại, bình phương khoảng cách do nhóm mua lại đóng góp là 3 ở W0 và 1 ở W4. Đây là lý do công thức nhân bằng 1/sqrt(m), không phải 1/m.

**Rủi ro:** W4 tăng tỷ trọng tương đối của nhóm diversity từ 8,33% lên 20% dù `distinct_products` bị ảnh hưởng bởi độ dài lịch sử. Không mặc định W4 tốt hơn W0. Partial weighting là phép kiểm tra độ nhạy, không phải kết quả đã được chứng minh.

### 3.3. Thứ tự pipeline và cách ablation trọng số

1. Tính feature từ prior, giữ bản raw để profiling.
2. Áp dụng transform đã khóa ở mục 2.
3. Fit StandardScaler trên tập fit, transform các split.
4. Chọn cột theo feature set.
5. Nhân trọng số nhóm trên các cột đã chuẩn hóa.
6. Fit model trên dữ liệu có trọng số; predict trên dữ liệu được transform tương ứng.

Không StandardScaler lại sau bước 5, vì sẽ triệt tiêu tác động của weighting. Lưu danh sách cột, group mapping, alpha và vector trọng số cùng model. Kiểm tra với unit test rằng W0 giữ nguyên ma trận và W4 cho tổng bình phương trọng số mỗi nhóm bằng 1 khi dùng active-group policy.

Khi bỏ feature cần phân biệt:

- **Frozen weights:** m_G lấy từ Full12 (2,3,1,3,3). Chỉ xóa cột, không thay hệ số các cột còn lại. Dùng để cô lập tác động loại feature ở một alpha cố định.
- **Rebalanced weights:** m_G là số feature còn lại trong nhóm. Bỏ cả nhóm thì không có đóng góp nhóm đó. Dùng để đánh giá một biểu diễn mới đã cân bằng lại. Đây là thay đổi đồng thời về feature lẫn weighting nên không diễn giải như LOFO thuần túy.

Với Representative5, mỗi nhóm chỉ có một feature, tất cả hệ số đều bằng 1 nếu dùng active-group policy; không cần chạy lặp các alpha tương đương. Có thể giữ frozen weights như đối chứng phụ nhưng phải gắn nhãn rõ.

### 3.4. Đo ảnh hưởng thực tế trước khi kết luận

- Đóng góp khoảng cách của feature j trên cặp khách x,y: $(z_{xj}-z_{yj})^2 / d^2(x,y)$; nhóm là tổng các feature thành viên. Với weighted space dùng z' tương ứng. Bỏ/ghi nhận cặp có tổng khoảng cách bằng 0.
- Lấy mẫu cặp ngẫu nhiên, cặp láng giềng, và các khách gần ranh giới (ví dụ khoảng chênh giữa khoảng cách bình phương đến hai centroid gần nhất nhỏ). Với khách gần ranh giới, ưu tiên phân tích chênh lệch đóng góp giữa hai centroid thay vì gọi đó là pairwise contribution của hai khách.
- BSS theo feature: $BSS_j=\sum_c n_c(\bar z_{cj}-\bar z_j)^2$. Báo cáo $BSS_j/\sum_l BSS_l$ và tổng theo nhóm; đồng thời báo cáo $\eta_j^2=BSS_j/TSS_j$ để phân biệt tỷ trọng BSS và tỷ lệ phương sai của riêng feature.
- BSS share trên weighted space và fixed reference space trả lời các câu hỏi khác nhau; lưu cả hai. BSS là mô tả phân hoạch, không chứng minh quan hệ nhân quả hoặc feature importance độc lập.

### 3.5. Lưu ý theo thuật toán

K-means và GMM spherical chịu tác động hình học trực tiếp của scaling. Với GMM diagonal, tied và full, phép scaling đường chéo khả nghịch có thể được hấp thụ vào tham số covariance tại nghiệm tương ứng. Khác biệt thực tế có thể do initialization, regularization, tối ưu cục bộ và sai số số học. Do đó không mặc định weighting có cùng tác động lên mọi thuật toán; ưu tiên screening weighting với K-means, dùng GMM để xác nhận một số cấu hình đại diện. Không so sánh BIC trực tiếp giữa các feature space/transform/scale khác nhau.

## 4. Phase A — Phân tích khả năng đại diện trong từng nhóm

Thực hiện cho mọi nhóm, không chỉ G4. Mục tiêu là kiểm tra thông tin chung, thông tin riêng và độ tin cậy của phép đo. Không có ground truth về khía cạnh tiềm ẩn; gọi đây là representativeness, không phải supervised feature importance.

### A1. Intra-group Correlation

- Tính Pearson trên feature raw và feature sau transform; Spearman trên raw (các transform đơn điệu không làm đổi thứ hạng trừ sai số/ties).
- Xuất correlation matrix toàn bộ 12 biến và context; heatmap riêng mỗi nhóm; kiểm tra correlation giữa các nhóm để không bỏ sót redundancy chéo.
- Với cặp nghi vấn, vẽ hexbin/scatter, kiểm tra quan hệ phi tuyến, heteroscedasticity và ảnh hưởng của n_orders.
- Không dùng ngưỡng correlation cứng để tự động loại biến. Nhóm G3 chỉ có một biến nên correlation nội nhóm không áp dụng; đánh giá độ tin cậy và global ablation riêng.

### A2. Intra-group PCA và bảo toàn thông tin

- Fit PCA trên từng nhóm đã transform/standardize của train, không whitening ở lượt chính. Transform validation.
- Xuất eigenvalues, explained variance ratio, cumulative ratio, loading và correlation của từng feature với PC1.
- PC1 cao gợi ý có thể biểu diễn ít chiều, nhưng không đảm bảo một feature gốc thay thế được PC1, cũng không đảm bảo bảo toàn thông tin phân cụm. Với nhóm một chiều, PCA không cung cấp bằng chứng lựa chọn.
- Đo trực tiếp cho mỗi tập con: correlation Spearman giữa khoảng cách cặp điểm trong tập con và khoảng cách trong toàn nhóm, trên cùng tập cặp validation cố định; tùy chọn thêm reconstruction error/R² dự đoán các feature bị bỏ bằng mô hình đơn giản fit train. Đánh giá reconstruction trên validation, không coi đây là mục tiêu phân cụm duy nhất.

### A3. Intra-group Clustering và Ablation toàn bộ tập con

Với mỗi nhóm, sinh tất cả tập con không rỗng. Mỗi nhóm m biến có 2^m - 1 tập con. Tổng số cấu hình theo nhóm là 3 + 7 + 1 + 7 + 7 = **25** (bao gồm cả full-group). Với G3 chỉ một cấu hình; không suy ra biến đó tốt vì không có đối thủ.

Ví dụ G4:

| ID | Tập feature |
|---|---|
| R0 | Reorder + Recent + Jaccard |
| R1 | Reorder |
| R2 | Recent |
| R3 | Jaccard |
| R4 | Reorder + Recent |
| R5 | Reorder + Jaccard |
| R6 | Recent + Jaccard |

Dùng K-means W0 trước; chạy k=2..8, seed 42 cho screening. Giữ cùng k khi so sánh với full-group; seed 43/44 và resampling chỉ chạy cho shortlist Tier2 đã khóa, không mở xác nhận riêng ngoài trần ngân sách. Với mỗi model, predict cùng validation và báo cáo:

- ARI với full-group cùng k/seed trên toàn validation.
- Native Silhouette và DBI (chỉ mô tả trong native space).
- Reference Silhouette/DBI: **mọi phân hoạch của một nhóm được đánh giá trên cùng full-group space** đã chuẩn hóa. Điều này cho phép đối chiếu các ứng viên trong cùng nhóm, dù reference có thể ưu ái các chiều đã bị bỏ. Không so sánh trực tiếp score giữa các nhóm khác nhau.
- Eta-squared của log1p(n_orders), cluster size, per-cluster profile các feature trong nhóm, kể cả feature bị loại.
- ARI giữa seed và resampling stability chỉ dành cho tối đa 5 cấu hình model trong shortlist Tier2, tính cả đối chứng full-group nếu đưa vào; không gọi seed-only là resampling stability.

ARI cao với full-group chỉ chứng minh khả năng tái tạo phân hoạch đó; full-group có thể chứa nhiễu. Silhouette cao trong 1D không đủ lý do chọn feature vì chia một phổ liên tục cũng có thể đạt điểm cao.

### A4. Feature Measurement Reliability — protocol bắt buộc

**Thực nghiệm chính là prefix truncation**, dùng cùng một cohort khách thuộc **train chính thức có ít nhất 20 đơn prior**. Khóa và lưu user_id/hash của cohort trước tính toán; cả ba cửa sổ dùng đúng cùng khách, không lấy ba cohort theo từng độ dài. Không dùng khách validation hoặc test cho reliability này. Lưu inner-split membership để các phân tích selection vẫn tuân thủ mục 7.1.

- Tính lại **toàn bộ 12 feature** từ **5, 10 và 20 đơn prior đầu tiên**, theo order_number=1..L. Mốc tham chiếu là **20 đơn**, không gọi là ground truth hoặc hành vi ổn định tuyệt đối.
- Giữ nguyên công thức/schema hiện tại: mean gap/IQR bỏ structural missing ở đơn đầu; gap0 hợp lệ, gap30 giữ nguyên cap; basket mean/IQR/trend dùng đúng prefix; Jaccard dùng L−1 cặp giỏ liền nhau bên trong prefix; distinct đếm sản phẩm khác nhau trong prefix.
- Reorder toàn prefix chỉ dùng đơn order_number>=2. Recent dùng tối đa **5 đơn hợp lệ cuối trong prefix**, cũng loại đơn đầu khỏi eligibility. Prefix5 có **4** đơn hợp lệ nên recent dùng 4; prefix10/prefix20 dùng 5. Tử số/mẫu số là tổng dòng mua lại/tổng dòng sản phẩm tương ứng, không trung bình tỷ lệ từng đơn. Giữ n_recent_orders thực tế.
- Không âm thầm đổi công thức, quantile interpolation, mẫu số, gap cap hoặc cách đo slope. Gặp discrepancy/missing bất thường phải báo và dừng phần phụ thuộc, không impute/loại khách để tiếp tục.
- Với feature f, định nghĩa sai khác có dấu **delta_L=f(prefix L)−f(prefix20)**, L=5,10. Báo cáo n hợp lệ, Spearman với prefix20, **median absolute difference**, median signed difference, Q1/Q3 và IQR của signed difference, cùng phân phối signed/absolute difference (ECDF/histogram và phân vị đuôi). So ở đơn vị gốc; ghi rõ biến/đơn vị. Prefix20 tự so có delta0; Spearman của feature hằng ghi undefined kèm lý do, không thay bằng0 hoặc1.
- Phân biệt ba nguồn khác biệt: lượng lịch sử quan sát; thay đổi hành vi trong các giai đoạn mua; tính tích lũy của feature. Riêng distinct là đếm tích lũy, không diễn giải mức tăng theo L là sai số đo thuần túy. Đây không phải thiết kế đủ để tách nhân quả ba nguồn trên.
- Thống kê theo cohort n_orders (3–5,6–10,11–20,21–50,51–99) là mô tả hỗ trợ trên train, không thay cohort>=20 của phép so prefix chính.
- **Suffix truncation, prefix30 và random/repeated subsampling là Tier3**, chưa bắt buộc; không thêm vào ngân sách Tier1/2. Không xáo trộn thứ tự khi tính gap, trend hoặc Jaccard.

### A4.1. Feature cache cho lịch sử đã cắt

Tái sử dụng order-level cache hiện có cho những thông tin đủ: user/order_number, gap, giờ/mã ngày, basket_size, reordered_items, previous_overlap. Có thể tính lại 11 scalar ngoài distinct từ cache này; Jaccard bỏ overlap của đơn đầu prefix và chỉ dùng cặp2..L. Việc tính aggregate của từng prefix là cần thiết, không lấy scalar full-history rồi gán lại cho prefix.

**Bổ sung một bước đọc prior-items một lần** để tính cumulative distinct_products tại 5/10/20. Chỉ liên kết item với khách trong cohort và order_number<=20. Reduce first_order_number của mỗi (user_id,product_id) trên toàn bộ các chunk, rồi đếm số first occurrence<=5,<=10,<=20. Có thể partition theo user để giới hạn RAM; không cộng unique count từng chunk vì sẽ đếm lặp. Không quét toàn bảng prior-items riêng cho từng cửa sổ.

Xuất **`truncated_history_features.parquet`** ở thư mục artifact mới, một hàng cho mỗi (user_id,prefix_orders), khóa duy nhất; giữ12 feature gốc, context/mẫu số thực tế, split/inner membership và prefix_orders thuộc {5,10,20}. Manifest kèm cohort IDs/hash, source/code/schema hash, công thức, W=5, quantile policy, dtypes và trạng thái kiểm tra. Không ghi đè dữ liệu gốc. Xác minh dependency/engine Parquet ở preflight; nếu thiếu thì báo trước khi cài, không âm thầm đổi định dạng.

Kiểm tra cùng cohort có đúng 3 hàng/khách, số đơn/gap/cặp Jaccard lần lượt L, L−1, L−1; distinct không giảm khi tăng prefix; recent dùng4/5/5 đơn; aggregate đối soát với fixture tính tay và mẫu kiểm tra đã khóa. Cache này được tái dùng cho Reliability và History Stability sau này. Bảng prefix ở đơn vị gốc không thay thế cache scaler/model theo từng fit scope.

### A5. Kết luận mỗi nhóm

Xuất một bảng/scorecard gồm: feature/tập con, redundancy, bảo toàn hình học, ARI với full-group, reference metrics, reliability, history association, thông tin nghiệp vụ được giữ/mất, đề xuất keep / profiling-only / redesign / chưa đủ bằng chứng.

Không cộng các metric thành một điểm tổng hợp tùy ý. Giữ các ứng viên không bị trội hoàn toàn theo nhiều tiêu chí (Pareto) và ghi rõ trade-off. Không ép mỗi nhóm giữ một biến. Kết luận A chỉ hình thành danh sách ứng viên, chưa khóa feature cuối vì đóng góp có thể thay đổi khi kết hợp giữa các nhóm.

## 5. Phase B — Ablation toàn cục và Representative5

### B1. Full12 W0 baseline fitting

Dùng đúng transform/scaler đã khóa. Tái sử dụng grid Full12 hiện có khi tương thích. K-means k=2..8. GMM k=2..8 với `spherical`, `diag`, `tied`, `full` nếu chưa có; ưu tiên seed 42 cho grid, xác nhận các cấu hình đại diện bằng seed 43/44. Grid này là baseline/pilot cho feature screening; chưa phải final algorithm selection.

### B2. Global LOFO và LOGO

- LOFO: bỏ từng feature khỏi Full12, đủ 12 cấu hình, kể cả các feature trước đây chưa bị nghi ngờ. Giữ W0 để cô lập tác động loại biến. So với Full12 cùng k, seed, sample.
- LOGO: bỏ lần lượt từng nhóm G1..G5. G3 trùng với LOFO distinct, deduplicate. Giữ thêm ablation bỏ riêng hai concentration đã chạy và tổ hợp bỏ distinct + hai concentration như đối chứng theo giả thuyết EDA.
- Chạy K-means trên tất cả cấu hình với k=2..8 seed 42; báo cáo fixed-k paired contrasts và retuned-k riêng. GMM fixed k=2/full, seed 42 cho 18 cấu hình global ablation đã định trong Tier1. Retune GMM ngoài phạm vi này là Tier3 nếu chưa được đưa rõ vào cấu hình shortlist Tier2. Nếu pilot không đáp ứng ngân sách, dừng để xin điều chỉnh; không tự bỏ các lượt GMM bắt buộc.
- Có thể mở rộng Leave-Two-Features-Out (66 cặp) hoặc tất cả 31 tập con nhóm khi cần kiểm chứng tương tác chéo; đây là phần mở rộng, không phải điều kiện phải chạy trước Representative5. Các interaction trong cùng nhóm đã được phủ ở Phase A.

### B3. Representative5: exhaustive 54 tổ hợp

Không chọn thủ công năm biến rồi chỉ chạy một cấu hình. Lấy Cartesian product của ứng viên gốc trong từng nhóm:

```
G1 = [mean_gap, gap_iqr]
G2 = [mean_basket, basket_iqr, basket_size_trend]
G3 = [distinct_products]
G4 = [reorder_rate, recent_reorder_rate, basket_jaccard_mean]
G5 = [daytime_order_share, hour_concentration, weekday_concentration]
```

Tổng 2 × 3 × 1 × 3 × 3 = **54** tập feature, mỗi tập đúng 5 feature. Mỗi feature sau StandardScaler có trọng số 1, tương đương cân bằng nhóm danh nghĩa khi mỗi nhóm có một biến.

- Screening: K-means, 54 × 7 giá trị k (2..8) × 1 seed = **378 lượt fit** trước khi trừ cache. Nếu chạy 3 seed toàn bộ thì 1.134 lượt. Chi phí tính Silhouette có thể lớn hơn fit, phải pilot cả fit + scoring + IO.
- Xác nhận: chạy seed 43/44 và resampling cho shortlist, ưu tiên những ứng viên không bị trội trên nhiều tiêu chí, không chỉ score native cao.
- GMM: dùng cùng feature set shortlist để kiểm chứng khả năng tổng quát theo thuật toán; không cần nhân toàn bộ 54 với bốn covariance và ba seed trước khi đo chi phí.
- G3 chỉ có distinct nên mọi Representative5 đều chứa nó. **54 tổ hợp không kiểm chứng được tính cần thiết của diversity**. Đối chứng riêng không có G3 (54 tổ hợp 4 feature nếu chạy toàn bộ, hoặc matched ablation trên shortlist) thuộc Tier3, chỉ chạy sau chấp thuận riêng. Các tập 4 feature phát sinh từ việc bỏ G3 chỉ là thí nghiệm mới từ Full12, không phải baseline 4 biến.
- Chỉ dùng profiling nếu feature không được chọn; không xóa cột khỏi artifact raw.

## 6. Phase C — Đối chứng weighting và adaptive selection

| ID | Feature set | Weight policy | Vai trò |
|---|---|---|---|
| M0 | Full12 | W0 | Baseline chính thức |
| M1 | Full12 | W4; W1–W3 sensitivity | Kiểm chứng group weighting khi số chiều không đổi |
| M2 | Representative5 | W0 (tương đương active W4) | Kiểm chứng giả thuyết đúng một biến mỗi nhóm |
| M3a | Adaptive subsets | W0 | Đối chứng hiệu ứng chọn feature thích ứng |
| M3b | Cùng adaptive subsets với M3a | W4; tùy chọn W1–W3 | Kiểm chứng hiệu ứng weighting sau feature selection |

Adaptive subsets: mỗi nhóm được giữ một hoặc nhiều biến khi có thông tin bổ sung; cho phép bỏ cả nhóm nếu phép đo không đáng tin cậy hoặc không phục vụ mục tiêu. Bắt đầu từ các ứng viên Phase A/B, dùng các thay thế/thêm biến theo cặp và các tập con nhóm đã xác định trước. Giới hạn cứng **tối đa 20 feature sets adaptive** trong Tier2; screening K-means W0/W4, k=2..8, seed 42. Các thử nghiệm ngoài phạm vi này thuộc Tier3 và cần chấp thuận riêng. Không thử mù 4.095 tập con feature làm mặc định.

M0 vs M1 cố định feature và k để cô lập weighting. M3a vs M3b cố định tập cột để cô lập weighting. M2 vs M3a kiểm tra hiệu ứng giữ số chiều linh hoạt ở W0; M2 vs M3b so sánh hai pipeline tổng thể, không quy mọi khác biệt chỉ cho việc giữ thêm biến. Không so sánh các mô hình khác k/covariance rồi quy nguyên nhân chỉ cho feature.

Chạy W0–W4 trên Full12 trong Tier1. Adaptive đã khóa chỉ chạy W0/W4 trong Tier2. Partial weighting W1–W3 trên adaptive hoặc weighted LOFO bổ sung thuộc Tier3. Với weighted LOFO, phân tách frozen và rebalanced. Với M2, active-group weighting tương đương nên không chạy lặp vô ích.

## 7. Protocol đánh giá và chống selection bias

### 7.1. Split và quy trình lựa chọn

**Quyết định bắt buộc: screening dùng inner-fit/inner-screen 80/20 theo user_id, seed 42, nằm hoàn toàn trong train chính thức 144.346 khách.** Giữ nguyên validation 30.931 và test 30.932 khách. Người triển khai không được tự chọn giữa inner split và screening trực tiếp trên validation để thuận tiện tái sử dụng artifact.

- Sinh/lưu IDs và hash của hai inner split trước pilot; cùng IDs áp dụng mọi biểu diễn/thuật toán trong screening. Khóa quy tắc làm tròn số khách và thứ tự sinh split trong manifest để tái lập.
- Mọi transform có tham số, StandardScaler, PCA và model của screening chỉ fit **inner-fit**; metric lựa chọn tính trên **inner-screen**. Không dùng cache chuẩn hóa đã fit toàn train để chia inner-fit/inner-screen. Có thể tái sử dụng feature raw/prior aggregates đã xác thực, nhưng phải tạo cache scaler/matrix/reference mới đúng scope.
- Chốt tối đa 5 cấu hình model từ inner-screen, sau đó fit lại trên toàn train chính thức và đánh giá trên validation chính thức. Không so inner-fit và full-train như một cặp ablation; các đối chiếu phải cùng scope/split/reference.
- Artifact37 lượt cũ chỉ tái dùng khi đúng full-train confirmation hoặc đối chiếu lịch sử và toàn bộ chữ ký tương thích; không thay cho fit của inner screening. Validation đã được xem trong nghiên cứu trước, không tuyên bố nó hoàn toàn độc lập với lịch sử nghiên cứu.
- Không tự chuyển về exploratory selection trên validation. Nếu không thực hiện được inner protocol, dừng và xin quyết định sửa specification trước mọi batch phụ thuộc.
- Không dùng test để tính reliability, screening, chọn feature/alpha/k/covariance/ngưỡng hoặc pilot. **Không chạy final test** trong scope này; không thêm đơn cuối Kaggle vào feature.
- Khóa cùng mẫu scoring5000 user_id inner-screen cho screening và giữ mẫu validation5000 hiện có cho confirmation, lưu đúng thứ tự/hash. Mẫu nhỏ chỉ được dùng ở pilot nếu được chấp thuận và ghi rõ; không tự giảm mẫu batch để đáp ứng ngân sách.

### 7.2. Các không gian đánh giá

| Không gian | Cách dùng |
|---|---|
| Native | Fit/predict và mô tả silhouette, DBI trong biểu diễn của model |
| Common-pair | So sánh A0 và ablation trên đúng tập cột chung, với transform/scaling/weight tham chiếu giống nhau |
| Fixed reference R0 | Tất cả nhãn được đánh giá trên Full12 chuẩn hóa, W0 |
| Fixed reference R1 | Tất cả nhãn được đánh giá trên Full12 chuẩn hóa, W4 (phân tích độ nhạy) |
| Full-group reference | So sánh tập con trong cùng một nhóm ở Phase A |

Không fit lại khi tính metric reference: dùng nhãn đã predict của mỗi model và ma trận reference chung. Không xếp hạng trực tiếp delta từ các common-pair khác nhau. R0/R1 có thể thiên về các chiều không cần thiết; không coi là chuẩn chân lý. Native silhouette giữa các số chiều/weights khác nhau không trực tiếp tương đương. Cần đọc song song các kết quả.

### 7.3. Metric cần xuất

- Silhouette mean/median, per-cluster, tỷ lệ âm và gần 0; DBI; inertia cho K-means (chỉ so trong cùng biểu diễn).
- ARI so với Full12/cấu hình nhóm cùng k/seed; ARI giữa các seed; resampling ARI/NMI trên cùng tập đánh giá.
- Eta-squared của log1p(n_orders) trên toàn validation. Thấp hơn là tín hiệu hữu ích nếu mục tiêu muốn giảm liên hệ lịch sử, không phải objective duy nhất và không phải bằng chứng nhân quả. So sánh ưu tiên trong cùng k vì số cụm cũng có thể ảnh hưởng eta².
- Cluster size/tỷ trọng, BSS/eta² theo feature và group, profile raw units (median, Q1/Q3) cho đủ 12 feature, context, 31 tỷ lệ profiling.
- GMM: BIC/AIC trên train và log-likelihood validation chỉ so trong cùng biểu diễn, posterior confidence/entropy, convergence.
- Fit time, scoring time, IO time, memory, lỗi và số lần khởi tạo.

Nếu một cấu hình chỉ cho một nhãn hợp lệ hoặc k không khả thi do số giá trị phân biệt, đánh dấu metric undefined/skipped, không gán 0 giả tạo. Lưu cluster size để phát hiện cụm nhỏ. Không loại khách sau khi fit chỉ để nâng Silhouette.

### 7.4. Quy tắc lựa chọn ứng viên

Dùng multi-criteria screening thay vì chọn max Silhouette native: chất lượng trên reference/common, độ ổn định, history association, phân biệt hành vi, độ tin cậy phép đo, kích thước cụm và mức độ đơn giản. Báo cáo Pareto front và đánh đổi. Khi hai cấu hình có hiệu quả tương tự trong biến động seed/resampling, ưu tiên biểu diễn ít chiều và dễ giải thích hơn. Không coi ARI với Full12 càng cao càng tốt nếu mục tiêu là thay đổi một phân hoạch có vấn đề.

Trước khi mở rộng grid, thống nhất tiêu chí nghiệp vụ tối thiểu, ngân sách shortlist và cách xử lý tie. Giới hạn cứng **shortlist tối đa 5 cấu hình model tổng cộng**, không phải5 mỗi thuật toán hoặc5 feature sets rồi nhân k/covariance. Mỗi cấu hình khóa feature set, weight policy/alpha, thuật toán, k, covariance và hyperparameters; seed là lượt lặp. **Phải gồm Full12 W0 làm đối chứng**; mọi đối chứng cần xác nhận đều tính trong 5 slot, không sinh baseline ngoài ngân sách. Bao phủ các họ M0–M3 khi khả thi trong trần này. Không đặt ngưỡng Silhouette phổ quát hoặc điều chỉnh ngưỡng sau khi thấy kết quả để làm đẹp báo cáo. Nếu không có ứng viên nào vượt trội, báo cáo kết quả âm và giữ Full12 hoặc các đối chứng để chẩn đoán tiếp.

## 8. Độ ổn định, profiling và diễn giải

- Seed42/43/44: cùng tập fit, khác initialization. Báo cáo từng seed, median/IQR; ba cặp ARI không độc lập, không suy ra CI hay p-value từ chúng.
- Resampling Tier2 bắt buộc cho shortlist: lấy **80% train chính thức không hoàn lại,10 lần**, cùng10 tập user_id cho mọi cấu hình; sampling seed 42..51, model seed 42 cố định để phân biệt với nhạy khởi tạo. Khóa quy tắc làm tròn/IDs/hash trong manifest. Fit lại scaler/PCA có tham số và model trên từng mẫu, giữ nguyên feature/weight policy/k/covariance/hyperparameters, predict cùng validation. Không dùng scaler full-train cho resample. Báo cáo ARI/NMI, profile stability, cluster-size variability; ghép nhãn nếu so centroid/profile theo cụm.
- Phân biệt feature selection, feature reliability và cluster stability. History truncation test cũng không tương đương resampling theo khách.
- Profiling feature đã dùng: diễn giải cơ chế phân hoạch. Profiling feature bị loại: mô tả thông tin liên quan, không phải xác thực độc lập nếu tương quan với feature đã dùng. Biến thời gian/sản phẩm ngoài input và hành vi đơn kế tiếp có thể dùng để xác thực nghiệp vụ ở giai đoạn sau, không đưa kết quả tương lai vào feature selection trong phạm vi này.
- Không sử dụng p-value ANOVA thông thường để chứng minh khác biệt độc lập khi cụm được tạo từ chính feature.

## 9. Execution budget theo ba tier và checkpoint

### 9.1. Tier1 — Screening bắt buộc, dự kiến 760 lượt fit

Tất cả screening ở inner protocol, seed 42; các lượt fit là lần gọi model.fit bên ngoài, không nhân n_init vào số fit. n_init và số khởi tạo nội bộ vẫn phải ghi riêng.

| Stage | Phạm vi | Lượt fit danh nghĩa |
|---|---|---:|
| B0 | K-means Full12 W0, k2..8 | 7 |
| A3 | K-means25 tập con nội nhóm × 7 k | 175 |
| B2 | K-means12 LOFO × 7 k | 84 |
| B2 | K-means4 LOGO không trùng LOFO distinct × 7 k | 28 |
| B3 | K-means54 Representative5 × 7 k | 378 |
| C | K-means Full12 W1–W4 × 7 k | 28 |
| B2 | K-means hai đối chứng: bỏ2 concentration; bỏ distinct+2 concentration; × 7 k | 14 |
| B0 | GMM Full12 W0,4 covariance spherical/diag/tied/full × 7 k | 28 |
| B2 | GMM full k2:12 LOFO+4 LOGO không trùng+2 đối chứng, seed 42 | 18 |
| **Tổng Tier1 dự kiến** | 700+14+28+18 | **760** |

Tier1 còn bao gồm reliability/prefix cache và các phân tích không fit clustering; chi phí đó không biến mất vì không nằm trong 760. Các hồi quy reconstruction tùy chọn, nếu chạy, phải có ledger fit riêng và chấp thuận Tier3, không ẩn ngoài ngân sách.

### 9.2. Tier2 — Adaptive selection và confirmation, tối đa 345 lượt fit

| Hạng mục | Phạm vi tối đa | Lượt fit tối đa |
|---|---|---:|
| Adaptive screening | 20 feature sets × W0/W4 × 7 k × seed 42, K-means | 280 |
| Confirmation trên toàn train | 5 cấu hình model × seed 42/43/44 | 15 |
| Resampling stability | 5 cấu hình model × 10 lần lấy 80% train | 50 |
| **Tổng Tier2 tối đa** | 280+15+50 | **345** |

Ít hơn 20 adaptive sets hoặc ít hơn 5 cấu hình shortlist làm tổng nhỏ hơn trần; các trọng số tương đương được deduplicate. Mỗi họ đối chứng cần xác nhận phải chiếm slot trong5 cấu hình. Không tự nhân thêm covariance/k/alpha hoặc số seed sau khi khóa shortlist. Khi dùng resampling50 lượt, model seed 42 cố định, chỉ tập khách thay đổi.

### 9.3. Tier3 — Mở rộng cần chấp thuận riêng

Chưa chạy Tier3. Bao gồm suffix truncation, random/repeated subsampling lịch sử, prefix30, Leave-Two-Features-Out66 cặp, exhaustive31 tập con nhóm hoặc4095 tập con feature, đối chứng bỏG3 trên Representative5 ngoài matched controls đã duyệt, partial weighting/weighted LOFO hoặc GMM retuning ngoài Tier1/2, thêm seed/resampling/feature sets và các mô hình mới. Phải có lý do, ma trận/số fit bổ sung và chấp thuận trước khi chạy. Tier3 không là điều kiện bắt buộc để hoàn tất Tier1/2.

### 9.4. Manifest, deduplication và ngân sách tài nguyên

Sinh **experiment_manifest.json** trước batch để đếm đúng theo canonical key (feature order, transform/scaler scope/hash, weights/policy, model hyperparameters, IDs/split, seed và phiên bản). Lưu số danh nghĩa, unique sau dedup, artifact tương thích tái dùng, lượt mới cần chạy, pilot đã thực hiện và lượt còn lại. Không tính pilot hai lần; không tái dùng artifact khác split/preprocessing; weighted policies khác nhau nhưng vector thực tế giống nhau được xác nhận tương đương trước dedup. Lỗi/skipped/nonconverged phải giữ trạng thái; skipped không tự coi là hoàn tất yêu cầu bắt buộc.

**Ngân sách ban đầu được đề xuất cho pilot để xác nhận/điều chỉnh:** distance cache 2 GiB, peak RAM toàn cây tiến trình không vượt 60% RAM hệ thống, tổng thời gian thực thi dự kiến 4 giờ (gồm feature cache/reliability, fit/predict, scoring và I/O; không chỉ model.fit). Đây không phải benchmark hoặc cam kết runtime. Đo RAM tổng và MemAvailable thực tế; 60% không đồng nghĩa máy đang có sẵn lượng RAM đó. Mọi điều chỉnh giới hạn phải được báo và chấp thuận tại checkpoint, không tự nới hoặc giảm phạm vi bắt buộc.

### 9.5. Representation-first distance cache

- Chuẩn bị một feature representation (cột+transform/scaler scope+weights+scoring IDs), tạo native distance matrix một lần; tái dùng cho mọi k/seed trong biểu diễn đó. k/seed không tạo cache khoảng cách mới khi dữ liệu và metric không đổi.
- Hoàn tất biểu diễn rồi **giải phóng native matrix**, đóng mmap/handle và thu hồi file native tạm theo policy; chỉ giữ metric/labels và metadata cần tái lập. Thay IDs do resampling hoặc thay scaler/scope phải tạo representation/cache key mới.
- Giữ fixed references R0/R1 và full-group/common-pair references khi cần; tất cả distance cache được giữ đồng thời thuộc **trần 2 GiB tổng**, không phải 2 GiB mỗi file. Quản lý eviction/recompute nếu vượt trần; không xóa checkpoint/model/feature cache để thu hồi distance cache.
- Báo dung lượng cache trên đĩa và resident RAM riêng; mmap không miễn chi phí RAM. Một ma trận 5000×5000 float64 khoảng 200 MB (0,186GiB); không hạ dtype/mẫu scoring nếu chưa kiểm tra tương đương và được chấp thuận.
- Peak RAM gồm worker, estimator, distance computation, metric/scoring copies và buffers; giới hạn số worker theo memory, kiểm tra oversubscription. Không giữ hàng trăm native distance matrices trong RAM hoặc trên đĩa.

### 9.6. Checkpoint bắt buộc sau pilot

1. **Preflight:** đối soát source/schema/artifact; khóa inner IDs và cache scope; sinh ma trận canonical đầy đủ, chỉ rõ các quyết định phương pháp còn chưa chốt.
2. **Pilot:** Full12, nhóm 3 biến, singleton, LOFO, Representative5 và W4; đo toàn bộ fit+predict+scoring+I/O/cache, kiểm tra reliability prefix và scaler scope bằng fixture, cùng unit test weighting. Pilot được gắn với lượt canonical tương ứng khi có thể, không sinh trial ngoài ledger âm thầm.
3. **Dừng sau pilot**, xuất báo cáo: correctness của reliability; feature nào tái dùng order cache/feature nào cần aggregate hoặc prior-items; ma trận cuối; số fit sau dedup và reuse; fit/scoring/I/O time; peak process-tree RAM; disk cache/peak cache; tổng thời gian dự kiến kèm giả định; lỗi và vấn đề phương pháp còn tồn tại.
4. Chỉ sau chấp thuận checkpoint mới mở Tier1/2 batch. Pilot và ngân sách 4 giờ không tự cấp quyền bỏ qua checkpoint. **Không dùng test, chưa chạy Tier3, không tự cắt thí nghiệm bắt buộc để đáp ứng ngân sách.** Nếu không đáp ứng RAM/time/cache, lưu checkpoint và đề nghị điều chỉnh; không âm thầm giảm k,seed,n_init,resampling hoặc mẫu scoring.
5. Handoff gồm kết quả thực tế, shortlist, fit ledger và hạn chế. Cluster tendency, final algorithm grid, deep diagnostics, HDBSCAN/business validation/final test vẫn ngoài scope lượt này.

## 10. Yêu cầu implementation, artifact và báo cáo

Tận dụng pipeline hiện có, không phá hủy artifact cũ. Tạo canonical feature set ID từ danh sách cột theo thứ tự chuẩn, weight policy, alpha, model config, split, seed, preprocessing/hash. Deduplicate các cấu hình thực sự tương đương; không deduplicate nếu metadata ảnh hưởng hình học (frozen/rebalanced khác nhau).

Cache transform/scaler/PCA/weighted views đúng inner/full-train/resample scope. Distance execution và ngân sách bắt buộc theo mục9.4–9.5. Tách thời gian fit/predict/scoring/I/O; checkpoint/resume lưu failed/skipped/converged. Không đưa artifact khác scope vào reuse chỉ vì trùng tên feature.

Artifact tối thiểu (đặt trong thư mục mới hoặc theo convention repo, không overwrite report cũ khi chưa review):

| Artifact | Nội dung |
|---|---|
| `experiment_manifest.json` | Feature groups, split, sample IDs/hash, transform, weights, grid, seed, version/hash |
| `intragroup_correlation.csv` | Pearson, Spearman, pairwise stats |
| `intragroup_pca.csv` | Variance ratio, loading, component stats |
| `feature_reliability.csv` | Prefix5/10 so20, Spearman/MAD/signed difference/IQR và phân phối, cùng cohort train>=20 |
| `truncated_history_features.parquet` | 12 scalar raw+context cho mỗi user_id/prefix_orders=5,10,20; cohort/inner membership và manifest đi kèm |
| `execution_budget.json` | Tier counts, dedup/reuse/new/remaining, pilot fit/scoring/I/O, peak RAM/cache, dự báo4h và checkpoint decision |
| `intragroup_metrics.csv` | 25 group subsets, metrics trên native/full-group |
| `feature_ablation_pairs.csv` | LOFO/LOGO, common-pair metric, delta, ARI, eta² |
| `representative5_metrics.csv` | 54 feature sets và các k/seed, reference metrics |
| `weighting_metrics.csv` | Alpha, actual weight vector, weight policy, native/reference metrics |
| `feature_contribution.csv` | Distance contribution, BSS/eta² theo feature và nhóm |
| `adaptive_metrics.csv` | Matched M3a/M3b, feature sets, trade-offs |
| `stability_metrics.csv` | Initialization và resampling, phân biệt rõ |
| `cluster_profiles.csv` | Profile raw, context và profiling features |
| `shortlist.json` | Ứng viên và rationale/đánh đổi/tiêu chí chưa đạt |
| `summary.md` | Kết quả thực tế, hạn chế và các quyết định cần review |

Hình: heatmap correlation, explained variance/loading nội nhóm, reliability theo n_orders, global LOFO/LOGO, Representative5 distribution hoặc bảng top/Pareto, native vs reference scatter, alpha sensitivity, BSS theo nhóm, profile heatmap và stability plots. Không cần vẽ hàng trăm hình riêng lẻ; bảng/manifest phải chứa toàn bộ kết quả, báo cáo tập trung vào kết luận và đối chứng.

Acceptance criteria: inner protocol bắt buộc; đúng cohort prefix train>=20 và cache Parquet; trần 20 adaptive/5 model shortlist, seed 42/43/44 và 10 resample 80%; manifest chính xác Tier1 dự kiến 760/Tier2 tối đa 345, checkpoint pilot đã được chấp thuận trước batch; không tự cắt lượt bắt buộc; đủ 12 feature baseline, đúng 5 nhóm, W0 tái hiện input tương ứng, W4 được unit test, đủ 25 tập con nội nhóm / 12 LOFO / 5 LOGO (deduplicate), đủ 54 representative sets hoặc báo rõ run nào skipped/failed, mọi đối chứng chung split/sample/metric, đầy đủ artifact và log, không sử dụng test để chọn mô hình, không bịa kết quả.

## 11. Prompt khởi chạy dành cho Codex

```
Đọc toàn bộ full12_representative_feature_weighting_plan.md và xem đây là
experimental specification cho giai đoạn feature selection/weighting.
Full12 là baseline chính thức duy nhất. Không đưa baseline 4 biến cũ vào.

1. Review codebase, schema, pipeline feature, scaler, artifacts, manifest,
   các lượt fit và ablation hiện tại; lập bảng phần tái sử dụng được/không.
2. Phản biện protocol, group mapping, weighting, common/reference-space
   metrics, selection bias, split và chi phí tính toán. Nêu mọi discrepancy,
   không tự ý sửa định nghĩa feature hoặc bỏ thí nghiệm.
3. Khóa inner 80/20 seed 42; tạo cache prefix5/10/20 cho cùng cohort train>=20,
   dùng 20 làm reference; recent eligibility đúng 4/5/5 đơn. Sinh manifest
   Tier1 dự kiến 760, Tier2 tối đa 345 sau dedup/reuse. Pilot đầy đủ chi phí
   reliability/cache/fit/scoring/I/O, unit tests weighting và leakage.
4. Dừng sau pilot: báo correctness reliability, cache reuse/recompute,
   matrix và số fit chính xác, fit/scoring/I/O, peak RAM/distance cache,
   dự báo tổng thời gian và vấn đề phương pháp. Kiểm chứng giới hạn ban đầu
   2 GiB distance cache/60% RAM/4 giờ. Chưa chạy batch/Tier3, không dùng test,
   không tự cắt giảm thí nghiệm bắt buộc để đáp ứng ngân sách.
5. Sau khi tôi duyệt checkpoint, thực hiện các phase screening/weighting/
   confirmation theo tài liệu; checkpoint/resume, ghi đủ lỗi và artifact.
```

Nếu muốn tự động chạy tiếp sau pilot, chỉ thay bước 4–5 khi đã chấp thuận ngân sách, phạm vi và tiêu chí lựa chọn; yêu cầu Codex tự dừng nếu sanity check thất bại hoặc vượt ngân sách. Không cho phép tự động chốt feature cuối chỉ dựa trên Silhouette.

## 12. Kết luận phương pháp luận

Không giả định mọi feature ngang nhau, cũng không giả định mọi nhóm ngang nhau hoặc mỗi nhóm chỉ cần đúng một feature. Full12 W0, Full12 weighted, Representative5 và adaptive matched controls là các giả thuyết biểu diễn cạnh tranh. Kết quả phải cho biết điều gì được giữ, điều gì bị mất, phân hoạch thay đổi ra sao, và liệu khác biệt có phù hợp với mục tiêu phân khúc hành vi hay không. Nếu kết quả chưa cho thấy cấu trúc cụm rõ, giữ kết luận trung thực và chuyển sang chẩn đoán cluster tendency ở giai đoạn tiếp theo.
