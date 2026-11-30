# Cập nhật đường dẫn hình clustering — 2026-11-30

Đã đổi đúng ba đường dẫn hình chương clustering từ `figures/clustering/...pdf` thành `img/...pdf`. File nguồn được sao chép nguyên byte vào `docs/final_report/img/`, không sửa nội dung hình hoặc artifacts gốc. Phần ngoài clustering giữ nguyên. Snapshot: `docs/final_report/baseline/final_report.before_img_paths_20261130.tex`.

Bản TXT để copy mới nhất: `docs/final_report/BAO_CAO_MOI_NHAT_ANH_IMG.txt`; bản `BAO_CAO_RUT_GON_MUC_TIEU_13_16_TRANG_VAN_BAN.txt` cũng đã đồng bộ cùng nội dung.

Cần upload đúng ba PDF vào thư mục `img` trên Overleaf, cùng cấp với `final_report.tex`:

- `fig_full12_intragroup_diagnostics.pdf`: chẩn đoán dư thừa/tương quan nội nhóm feature.
- `fig_plan02_main.pdf`: VAT/iVAT và Gap.
- `fig_plan05_future_by_history.pdf`: conditional future outcomes trên validation.

Không cần PNG cho ba lệnh chèn hiện tại. Các yêu cầu hình của phần thành viên khác không nằm trong danh sách này. Kiểm tra cả ba đường dẫn tồn tại, bản sao khớp byte nguồn và thay đổi chỉ giới hạn ở ba đường dẫn; chưa compile vì thiếu LaTeX engine.

---

# Rút gọn theo mục tiêu 13–16 trang văn bản — 2026-11-30

Đã sửa bản chính `docs/final_report/final_report.tex` và xuất **toàn bộ mã LaTeX mới nhất** sang `docs/final_report/BAO_CAO_RUT_GON_MUC_TIEU_13_16_TRANG_VAN_BAN.txt`. Hai file khớp từng byte. Khi copy sang Overleaf, dùng file TXT này; các file TXT tên cũ là bản xuất trước lượt rút gọn.

## Yêu cầu đã chốt từ khảo sát

- 1B: mục tiêu 13–16 trang **văn bản**, không tính bảng/hình hoặc phụ lục; khác mục tiêu 15–20 trước đây.
- 2B: được rút nhẹ 4.1, giữ nội dung và protocol.
- 3B: giữ đủ sáu cấu hình, giải thích ở mức tương đương và nêu vì sao không chọn các đối chứng.
- 4B: giữ giải thích riêng Hopkins, VAT/iVAT, PCA, uniform/Gaussian null, Gap và grid thuật toán.
- 5A: ưu tiên customer profiles, future behavior và final test.
- 6A: được vượt nhẹ nếu bằng chứng quan trọng cần thêm dung lượng; không giảm font hoặc đổi template để ép trang.

## Những gì đã thay đổi

Rút phần văn bản ngoài table/figure từ 7.650 xuống 6.089 đơn vị phân tách bằng khoảng trắng, giảm **20,41%**. Đây là thước đo lượng văn bản để đối chiếu biên tập, **không phải số từ ngôn ngữ học tiếng Việt hoặc số trang PDF**. Mức rút chủ yếu ở 4.1, giải thích preprocessing/feature selection lặp lại và phần thảo luận lặp kết quả. Những câu cần thiết về split, EDA toàn dataset, không sử dụng test cho model selection và hai bài toán độc lập vẫn còn.

Bảng sáu cấu hình hiện có các cột “Đã thử gì?” và “Vì sao chọn / không chọn cuối?”:

- Full12 W0: baseline bao phủ rộng nhưng còn dư thừa và liên hệ history.
- Full12 W4: tăng R1 nhưng không tăng R0; weighting chưa giải quyết định nghĩa feature nhạy history.
- Representative5: gọn và history thấp, nhưng bỏ các khía cạnh hành vi bổ sung.
- S4: ít dư thừa và giữ chất lượng tham chiếu, nhưng còn ba biến nhạy history.
- H1: giảm history nhưng bỏ diversity và mức nhất quán lịch mua.
- H2: được chọn vì giữ các góc nhìn trên bằng định nghĩa mới; thừa nhận giảm R0/R1 và bất định khi ít đơn.

Giữ giải thích từng nhóm phép thử tendency và grid như lựa chọn 4B. Giữ hồ sơ khách hàng, future validation, test outcomes/conditional contrasts và các kết quả bất lợi, đặc biệt minority membership và next-gap bất định. Giữ đủ bảy mục trong chương. Reliability chi tiết được bổ sung vào phụ lục cạnh phần tái lập; chương chính chỉ giữ kết quả tiêu biểu và giới hạn diễn giải.

## Kiểm tra và bảo vệ phạm vi

- Snapshot: `docs/final_report/baseline/final_report.before_13_16_prose_20261130.tex`.
- Diff: `docs/final_report/clustering_13_16_prose.diff`.
- Audit: `docs/final_report/clustering_13_16_prose_audit.json`.
- 18 bảng và cả ba hình của chương giữ nguyên văn; chỉ bảng tóm tắt sáu biểu diễn được bổ sung lý do lựa chọn. Không thay số liệu official, không chạy thêm thực nghiệm hoặc inference.
- Mở đầu, Cơ sở lý thuyết, Tổng quan dữ liệu và mọi phần trước chương clustering giữ nguyên. Phần 4.1 được rút theo phê duyệt 2B mới nhất, thay cho yêu cầu giữ nguyên của lượt trước.
- Sau chương clustering chỉ thêm đoạn reliability chi tiết trong phụ lục clustering; các phần association/recommendation/demo, kết luận chung và kê khai AI không đổi trong lượt này.
- Không duplicate labels, undefined references/citations hoặc lỗi thứ tự begin/end theo kiểm tra tĩnh. Các label được giữ nên cross-reference tiếp tục dùng tự động.
- Không sửa research code, raw data, locked artifacts, factual/analysis reports hay execution log. Nguồn metric và mapping artifacts tiếp tục theo hồ sơ review bên dưới; không tạo metric mới từ dữ liệu nghiên cứu.

## Giới hạn xác nhận độ dài

**Chưa xác nhận đạt 13–16 trang văn bản.** Môi trường vẫn thiếu `pdflatex`, `latexmk` và `tectonic`; chưa có PDF mới để đo số trang hoặc kiểm tra layout. Bản này đã được rút về lượng văn bản theo mục tiêu, nhưng không dùng tỷ lệ giảm chữ thay cho kết quả biên dịch. Khi kiểm tra PDF cần phân biệt trang chương tổng cộng với phần văn bản tương đương, vì yêu cầu hiện tại loại bảng/hình; giữ cùng quy ước khi đối chiếu hai bản. Cần compile và kiểm tra độ rộng bảng sáu cấu hình, float placement và khả năng đọc trước nộp. Không có yêu cầu quyết định biên tập nào còn chờ; những vấn đề ngoài scope/AI lịch sử vẫn được ghi bên dưới.

---

# Điều chỉnh theo mức báo cáo BTL — 2026-11-30

Đã cập nhật `docs/final_report/final_report.tex` sau khi người thực hiện trả lời đủ sáu câu khảo sát. Mục tiêu đã chốt: trình bày đã thử gì → kết quả → phân tích → lựa chọn; giải thích cách làm ngắn; giữ công thức cần thiết và cấu hình mô hình cuối; chuyển chi tiết xuống phụ lục; gộp bảng giải thích; trình bày đủ sáu cấu hình; gộp các mục sau feature selection; giữ soft budget 15–20 trang nội dung chính. Các ghi nhận bên dưới thuộc những lượt trước được giữ làm lịch sử.

## Nội dung hoàn tất

- **4.1:** giữ nguyên toàn bộ.
- **4.2 — Đặc điểm hành vi định hướng xây dựng đặc trưng:** thay phần EDA cũ bằng phân tích ngắn về lượng lịch sử/nhịp mua, giỏ/diversity, mua lặp lại và timing. Dẫn Chương 3/Bảng chất lượng dữ liệu thay vì kể lại missing và chặn gap; bỏ thống kê kích thước giỏ theo đơn đã xuất hiện ở chương luật. Giữ các số liệu cấp khách hàng cần cho lập luận. Không sửa EDA của thành viên khác.
- **4.3 — Xây dựng, tiền xử lý và lựa chọn đặc trưng:** sửa Bảng 9 thành sáu cấu hình Full12 W0, Full12 W4, Representative5 W0, S4 W0, H1 W0, H2 W0, cùng mức giải thích về điều được thử. W4 không còn được trình bày như một bộ feature riêng; S5 không được tính thành biểu diễn mới. Giữ bảng feature và chỉ số chính. Rút chi tiết kiểm tra implementation, phép chuẩn hóa/weighting và sàng lọc; giữ hai công thức hiệu chỉnh cần cho việc hiểu H2. Các kết quả confirmation, trade-off và hạn chế history vẫn còn.
- **4.4 — Thử nghiệm và lựa chọn mô hình:** gộp cluster tendency và so sánh thuật toán thành hai tiểu mục; giải thích ngắn cách đối chứng, giữ scope lấy mẫu và số lần lặp cần để đọc kết quả. Rút mô tả null generation, Pareto/tie-breaking và hyperparameters khỏi mạch chính, giữ chi tiết trong phụ lục. Giữ bảng null, bảng thuật toán và lập luận lựa chọn hai ứng viên.
- **4.5 — Đánh giá độ ổn định:** giữ initialization/resampling/history và bằng chứng bất lợi về GMM minority. Thay bảng giải thích riêng bằng cách giải thích ARI/NMI/Jaccard/retention ngắn ngay trong đoạn dẫn.
- **4.6 — Phân khúc khách hàng và kiểm chứng hành vi:** giữ profiling và future validation gần nhau; giải thích mục tiêu của hai lớp evidence trong đoạn dẫn, không thêm bảng thuật ngữ dài.
- **4.7 — Kết quả cuối cùng và hạn chế:** gộp final model, validation–test comparison, profiles, future test và thảo luận/hạn chế. Cấu hình GMM cuối được nêu rõ, protocol khóa chỉ giải thích ngắn; tên file/checksum và implementation audit để ở phụ lục.
- **Phụ lục:** thêm `Chi tiết kỹ thuật bổ sung` (`app:clu_technical_details`) để giữ các nội dung tra cứu chuyển khỏi chương chính, gồm bảy bảng giải thích kỹ thuật. Tổng 26 khối văn bản/bảng kỹ thuật được chuyển vào đây. Các hướng dẫn tái lập và bảng kết quả đầy đủ sẵn có không bị xóa.

## Mapping nguồn và bảo vệ số liệu

Số liệu tiếp tục dùng official artifacts đã mapping trong hồ sơ trước. Sáu cấu hình được đối chiếu với `artifacts/full12_feature_weighting/tier2/shortlist_binding.json`, các manifests screening/adaptive và định nghĩa H1/H2 trong `src/instacart_mining/features/history_adjusted.py`. Final model giữ theo `artifacts/single/final_stage_v1/final_model_source_lock.json`.

Các label nguồn giữ nguyên dù số mục thay đổi: `sec:clu_tendency` và `sec:clu_selection` thuộc 4.4; `sec:clu_stability` thuộc 4.5; `sec:clu_business` thuộc 4.6; `sec:clu_final` và `sec:clu_discussion` thuộc 4.7. Vì dùng cross-reference tự động, không hard-code số mục mới vào nội dung phần khác.

So sánh nguyên văn xác nhận **16 bảng định nghĩa/kết quả không đổi**: candidates, confirmation, history correlations, S4/H1/H2 trade-off, H2 schema, preprocessing, null, algorithm, training stability, history stability, transitions, future candidates, validation–test, profiles, future means và outcome contrasts. Các công thức/định nghĩa và chi tiết rút khỏi phần chính được giữ ở phụ lục; việc rút gọn không tạo số liệu mới. Ba hình official vẫn giữ nguyên.

## Kiểm tra phạm vi và LaTeX

- Snapshot: `docs/final_report/baseline/final_report.before_btl_simplification_20261130.tex`.
- Diff: `docs/final_report/clustering_btl_simplification.diff`.
- Audit: `docs/final_report/clustering_btl_simplification_audit.json`.
- Mọi nội dung trước 4.2, bao gồm Mở đầu, Cơ sở lý thuyết, dữ liệu chung và 4.1, giữ nguyên.
- Mọi nội dung sau chương clustering giữ nguyên, ngoại trừ phần thêm chi tiết kỹ thuật trong phụ lục clustering. Association mining, recommendation, demo, kết luận và kê khai AI hiện hành không bị sửa trong lượt này.
- Không có label trùng, reference/citation thiếu, lỗi thứ tự begin/end hoặc ký tự điều khiển ngoài ý muốn theo kiểm tra tĩnh.
- Môi trường vẫn thiếu LaTeX engine; chưa compile/visual QA, chưa đo số trang. Soft budget 15–20 được giữ theo yêu cầu, không tuyên bố đã đạt số trang khi chưa có PDF. Không cài thêm TeX hoặc chạy thực nghiệm.
- Không sửa dữ liệu, research code, official artifacts, factual/analysis reports hoặc execution log.

## Điểm còn cần xác minh

Các vấn đề ngoài scope và thông tin AI của những phiên nghiên cứu trước vẫn giữ theo hồ sơ trước, không được tự suy đoán. Cần compile và kiểm tra float placement, độ rộng bảng và số trang trước nộp. Các câu khảo sát về cách biên soạn của lượt này đã được trả lời đầy đủ, không còn chờ quyết định về cấu trúc/độ chi tiết.

---

# Review bổ sung theo hướng phân tích — 2026-11-30

Đã chỉnh trực tiếp `docs/final_report/final_report.tex` theo yêu cầu ưu tiên phân tích và giải thích kỹ thuật bằng bảng. **Giữ nguyên toàn bộ nội dung trước 4.2, bao gồm phần 4.1 người thực hiện đã sửa tay.** Không chạy lại nghiên cứu, inference, prediction hoặc scoring; không sửa code, data, official artifacts, factual/analysis reports và execution log. Phần hồ sơ cũ bên dưới được giữ làm lịch sử, không thay cho kết quả kiểm tra của lượt này.

## Nhận xét review và nội dung đã sửa

- **4.2:** bổ sung đoạn tổng hợp EDA dẫn tới yêu cầu biểu diễn; tách vai trò định hướng thiết kế khỏi bằng chứng lựa chọn feature.
- **4.3:** các mã Full12/W0/W4/S4/H1/H2 trước đây khó theo dõi; thêm bảng giải thích tại đầu phần. Thêm bảng preprocessing, bảng cách đọc metrics và bảng hiệu chỉnh history; giữ các bảng định nghĩa feature/công thức/schema đã có. Phân tích rõ giảm dư thừa khác giảm history dependence. Bổ sung lưu ý độ lệch tuyệt đối của distinct tích lũy và D3 không thuộc cùng estimand, nên không diễn giải mức giảm đó như cải thiện độ chính xác của cùng một đại lượng.
- **4.4:** thêm bảng nêu từng chẩn đoán là gì và dùng để trả lời điều gì; giữ giới hạn exploratory null, Hopkins và natural clusters. Chuyển chi tiết accounting fit sang phụ lục; dẫn provenance về phụ lục.
- **4.5:** thêm bảng giải thích covariance families, initialization, convergence settings và eligibility/Pareto. Bổ sung lập luận vì sao likelihood tốt hơn của GMM full không quyết định hard partition; giải thích yêu cầu đánh giá riêng nhóm thiểu số trước final selection.
- **4.6:** thêm bảng phân biệt ba loại stability và cách đọc ARI/NMI/Jaccard/retention. Thay ma trận không có tiêu đề hàng/cột bằng bảng chuyển nhóm có caption, label, population, nguồn và tổng hàng/cột. Bốn ô gốc 6475/708/62/363 giữ nguyên; tổng là cộng hàng/cột để đọc bảng, không phải thực nghiệm mới.
- **4.7:** tăng phân tích về hai lớp evidence, ý nghĩa profile và giới hạn đặt tên theo giá trị khách hàng. Thêm bảng giải thích outcomes/conditional contrast/bootstrap CI. Nêu rõ basket size, reorder share và new-product count liên hệ về định nghĩa; không coi ba outcomes như ba bằng chứng độc lập. Giữ bằng chứng next-gap bất định và giới hạn nhân quả.
- **4.8:** thêm bảng giải thích final locks, frozen preprocessing, checkpoint và posterior. Phân tích phạm vi generalization chỉ qua khách hàng khác trong cùng dataset; không dùng posterior cao để phủ nhận chồng lấn theo khoảng cách. Bổ sung cách diễn giải hai profile dựa trên những khác biệt thực sự được quan sát.
- **4.9 và kết luận/hướng phát triển clustering:** giữ nội dung vì đã theo logic RQ, có phân tích và hạn chế phù hợp; không thay đổi số liệu hoặc kết luận chỉ để tạo diff.
- **Phụ lục:** bổ sung một đoạn accounting được chuyển khỏi chương chính. **Kê khai AI:** chỉ cập nhật ô mục đích sử dụng Codex thuộc Huỳnh Minh Triết, phản ánh lượt review/biên tập này; không tự xác nhận công cụ ở các phiên nghiên cứu trước.

Tổng cộng bổ sung 9 bảng giải thích và chuyển 1 ma trận thành bảng chuyển nhóm. Mỗi bảng mới có caption/label, được dẫn từ nội dung và xác định nguồn. Không tạo hình mới; ba hình official có sẵn được giữ nguyên. Không thay đổi cấu trúc chương đã được tích hợp từ lượt trước.

## Mapping nguồn cho lượt review này

| Nội dung | Nguồn đối chiếu |
| --- | --- |
| Biểu diễn, preprocessing, history adjustment | Nội dung/công thức hiện có; `docs/report.md` 25.5–25.6; `docs/report_new.md`; specifications và nguồn implementation được chỉ mục trong phụ lục hiện hành |
| Tendency và giới hạn provenance | `docs/report.md` 27; source mapping artifacts trong phụ lục; không tính lại Hopkins/null/Gap |
| Thuật toán và quy tắc shortlist | `artifacts/single/plan03a/run/selection.json`, `plan04_model_shortlist.json`; bảng grid hiện hành |
| Minority transition | `artifacts/single/plan04a/run/history_transitions.csv`, lọc GMM model ID, window5, reference full |
| Final configuration/schema | `artifacts/single/final_stage_v1/final_model_source_lock.json`, `final_model_lock.json`, `final_segment_descriptions.json`; `FINAL_RESEARCH_STATUS.md` |
| Validation–test metrics/posterior | `internal_metrics_validation_vs_test.csv`, `posterior_validation_vs_test.csv`, `cluster_sizes_validation_vs_test.csv` trong final stage |
| Future means | `future_by_cluster_validation_vs_test.csv` trong final stage |

Đã kiểm tra lại **36 ô số liệu** trực tiếp từ CSV chính thức: 8 internal metrics, 8 posterior statistics, 16 future means và 4 transition counts. Không tuyên bố đã chạy lại toàn bộ kiểm tra 152 ô của lượt trước. Final source lock xác nhận GMM tied k=2 seed42, H2 ordered9 W0, ba log1p và frozen scaler; tên cụm khớp official descriptions. Hồ sơ kiểm tra số: `docs/final_report/clustering_analysis_review_numeric_checks.json`.

## Bảo vệ phạm vi và kiểm tra LaTeX

- Snapshot trước lượt sửa: `docs/final_report/baseline/final_report.before_analysis_review_20261130.tex`; không ghi đè snapshot cũ.
- Diff riêng: `docs/final_report/clustering_analysis_review.diff`.
- Audit riêng: `docs/final_report/clustering_analysis_review_audit.json`.
- So sánh nguyên văn xác nhận mọi nội dung trước 4.2 giữ nguyên: Mở đầu, toàn bộ Cơ sở lý thuyết, Tổng quan dữ liệu và 4.1.
- Toàn bộ phần sau chương clustering giữ nguyên, ngoại trừ đúng một ô kê khai AI của Triết và một đoạn accounting trong phụ lục clustering. Vì vậy association mining, recommendation, demo, constraints, kết luận hiện hành và nội dung thành viên khác không bị viết lại.
- Kiểm tra tĩnh không có label trùng, reference/citation thiếu, lỗi thứ tự begin/end hoặc control characters ngoài ý muốn. Không thêm tài liệu tham khảo.
- **Chưa biên dịch được:** không có `pdflatex`, `latexmk`, `xelatex` hoặc `tectonic`. Thử gọi `pdflatex` không tìm thấy executable; log: `docs/final_report/clustering_analysis_review_compile.log`. Không cài TeX trong lượt này. Chưa thể xác nhận số trang, float placement, overfull boxes và khả năng đọc PDF sau khi thêm bảng; cần compile/visual QA trước nộp. Số trang 15–20 vẫn là soft budget, chưa có số đo thực tế.

## Điểm cần reviewer hoặc người thực hiện xác nhận

- Các vấn đề ngoài scope đã ghi ở hồ sơ cũ (mô tả K-means/train trong Mở đầu, môi trường dùng chung, lời dẫn hai pipeline, thiếu tài nguyên của phần khác) vẫn chuyển reviewer; lượt này không review toàn bộ các phần đó.
- Chưa nhận câu trả lời riêng cho các lựa chọn về mức sửa 4.1 và cách review. Lượt này dùng phương án bảo toàn 4.1 và sửa trực tiếp phần còn lại theo lời yêu cầu tiếp tục, có snapshot/diff để review.
- Cần người thực hiện xem mức giải thích ở 4.3: bảng kỹ thuật đã có ba cột “thành phần – giải thích – vai trò/cách đọc”; xác nhận mức này đã đủ hay cần ví dụ minh họa bằng lời cho các công thức. Không tạo ví dụ có số rồi trình bày như kết quả thực nghiệm.
- Cần xác nhận công cụ/model AI và phân công implementation/kiểm thử ở các phiên nghiên cứu trước để hoàn tất phần kê khai; lượt này không suy đoán thông tin đó.

---

# Trạng thái hoàn thiện chương Customer Clustering

Ngày biên soạn: 2026-11-29 (GMT+07:00).

Đã viết và tích hợp chương clustering vào `docs/final_report/final_report.tex`, kèm kết luận/hướng phát triển riêng, phụ lục và hàng kê khai AI của Huỳnh Minh Triết. **Chưa có PDF toàn báo cáo đã biên dịch**: môi trường local thiếu LaTeX engine. Bản all-in-one cập nhật đã xử lý hình thiếu bằng khung giữ chỗ, nên hình không còn là điều kiện chặn biên dịch. Không chạy lại thí nghiệm, prediction, final scoring hoặc inference trong phiên viết.

## Tệp bàn giao

- `docs/final_report/final_report.tex`: bản báo cáo chính được chỉnh trực tiếp; repository không có `final_report.tex` ở root.
- `docs/final_report/figures/clustering/`: ba hình chính thức, mỗi hình có PDF và PNG; sao chép nguyên byte, không vẽ lại hoặc sửa hình.
- `docs/final_report/clustering_figure_sources.json`: nguồn và SHA256 từng hình bàn giao.
- `docs/final_report/baseline/final_report.before_clustering.tex`: snapshot trước chỉnh sửa; SHA256 `eab0052f4d620da80304bbaeb76565ddd222eea77e7078e374b4a98fe352ed9c`.
- `docs/final_report/clustering_report.diff`: diff với snapshot, không dựa vào Git của thư mục cha.
- `docs/final_report/clustering_report_audit.json`: kiểm tra phạm vi, labels, citations, references, environments và tài nguyên.
- `docs/final_report/clustering_numeric_checks.json`: 152 ô metric được đối chiếu trực tiếp bằng đọc artifacts, cùng kiểm tra final configuration/execution.
- `docs/final_report/clustering_figure_checks.json`: thông số kích thước và text bounding boxes của PDF nguồn; không thay thế kiểm tra layout toàn báo cáo.
- `docs/final_report/clustering_compile.log`: kết quả thử gọi `pdflatex`, báo không có executable.

Phụ lục nằm trực tiếp trong `final_report.tex`, không yêu cầu một tệp input LaTeX bổ sung. Chỉ ba hình clustering được gom vào thư mục bàn giao; các hình có sẵn của phần khác tiếp tục được tìm qua `../figures/`.

## Nội dung đã hoàn thành

Chương 4 gồm chín mục: phát biểu bài toán/split; EDA hành vi; xây dựng, tiền xử lý và lựa chọn feature; cluster tendency; algorithm selection; stability; profiling/future validation; final lock/test; thảo luận/hạn chế theo RQ1–RQ4.

Đã trình bày 12 candidates thuộc năm nhóm, công thức/đơn vị, context/profiling variables, structural missing, log1p/signed log1p, train-only scaling và weighting. Full12 W0 là baseline chính thức; bộ bốn biến cũ không được dùng làm baseline nghiên cứu. Đã giải thích S4, H1, H2, native/fixed-reference metrics, rarefaction theo đơn hàng và sự khác estimand giữa max-share và pairwise concentration.

Đã báo cáo grid 35 configurations, hyperparameters, eligibility/Pareto/tie-breaking; phân biệt likelihood/BIC của GMM với geometry của hard partition. Stability phân biệt initialization, refitting trên resamples và frozen prefix inference; giữ bằng chứng bất lợi về GMM minority, ARI/NMI và Jaccard.

Future validation/test có outcome definitions, eligible population, coverage, support từng cụm/cohort, mean outcomes, unconditional/conditional contrasts và bootstrap intervals. Đã giữ kết quả next-gap bất định, không khẳng định causal/business effects hoặc natural clusters. Original Instacart `eval_set` được phân biệt rõ với research user split; không tuyên bố research-test chưa từng xuất hiện trong EDA gộp.

Phụ lục bổ sung dataset/checksum version, dependency versions từ artifacts, specifications, ordered schema và frozen bundle, seed inventory, CLI đã đối chiếu source, model/lock identifiers, đủ 35 grid rows, sáu initialization seed pairs, mười resample rows, support và đủ 20 conditional contrasts trọng tâm mỗi split. Full feature search/ablation được dẫn tới tệp điện tử gốc để không chép hàng nghìn hàng vào PDF.

## Mapping mục và nguồn

| Mục/label LaTeX | Nguồn ưu tiên đã đọc/đối chiếu |
| --- | --- |
| 4.1 `sec:clu_problem` | `artifacts/customer_split.csv`; specifications Full12 và Plan01B–05; upstream H2 binding; source/evaluation locks; `FINAL_RESEARCH_STATUS.md` |
| 4.2 `sec:clu_eda` | `docs/report.md` mục 3–7, 11, 19; `docs/behavior_summary.json`, `docs/customer_summary.json`; các định nghĩa trong `features/customer_orders.py` |
| 4.3 `sec:clu_features` | `features/customer.py`, `customer_orders.py`, `recent_windows.py`, `history_adjusted.py`; `models/style_preprocessing.py`; Full12 specifications và locked adaptive rules; `artifacts/full12_feature_weighting/selection/` và `tier2/official_metrics.json` |
| Hiệu chỉnh history | `artifacts/plan01b_history_adjusted/evaluation/history_correlations.csv`, `prefix_reliability.csv`, `conditional_profiles_exact_n_orders.csv`; `artifacts/plan01b_reporting/comparison_metrics_with_native.csv`; final ordered feature schema trong source lock |
| 4.4 `sec:clu_tendency` | `artifacts/compact/plan02/h2_verified_v2_publication2/`: `binding.json`, `hopkins.csv`, `pca_metrics.csv`, `null_summary.csv`, `gap_curve.csv`, registry, figure manifest và accounting audit |
| 4.5 `sec:clu_selection` | `artifacts/single/plan03a/run/algorithm_grid.parquet`, execution manifest, selection, shortlist, per-cluster Silhouette và posterior summaries |
| 4.6 `sec:clu_stability` | `artifacts/single/plan04a/run/`: pairwise/initialization/resampling/history stability, history transitions, execution manifest; `history/manifest.json` |
| 4.7 `sec:clu_business` | `artifacts/single/plan05/h2_business_validation_v2/validation_final/`: profiles, eligibility, future pairwise/conditional, recommendation và manifest; `docs/report_new.md` phần business validation |
| 4.8 `sec:clu_final` | `artifacts/single/final_stage_v1/`: source lock, final lock, test execution manifest, `test_results/plan05_manifest.json`, toàn bộ `*_validation_vs_test.csv`, profiles, cohort manifest và bundle metadata |
| 4.9 `sec:clu_discussion` | Tổng hợp các nguồn trên; factual `docs/report.md` mục 25.5–33; analysis `docs/report_new.md` đoạn cuối; nhật ký thực thi và final research status |
| Kết luận clustering | Chỉ kết quả đã khóa/test và các limitations trong chương 4 |
| `app:clu_repro` | Source code CLI chỉ đọc; `docs/execution-log.md`; dependency lock/bundle metadata; specifications và official manifests; không chạy commands tái lập |
| Kê khai AI | Bằng chứng phiên Codex biên soạn hiện tại; records owner approval, checksums, test/replay evidence của các phiên nghiên cứu trước; phần chưa đủ bằng chứng được nêu rõ |

Thứ tự ưu tiên là execution artifacts → locks/factual report → analysis → historical plans. Các đoạn plan còn ghi pending/blocked không được dùng thay trạng thái final complete. Recommendation cũ chỉ giải thích lựa chọn; final configuration lấy từ **official lock**, không từ recommendation.

## Số liệu đã đối chiếu

- Research split: train 144.346, validation 30.931, held-out test 30.932; inner-fit 115.476, inner-screen 28.870; distance sample 5.000.
- Full12/S4: correlation reorder/recent 0,9342; confirmation ba seed và các giá trị fixed-reference/history được đối chiếu với official metrics và factual/analysis reports. Không so native Silhouette khác spaces để xếp hạng representation.
- History adjustment: Spearman diversity 0,67306 → 0,08077; hour concentration −0,61474 → 0,17921; weekday −0,45383 → 0,06866; bảng reliability và cohort profiling đúng scope.
- Tendency: Hopkins 30 lần, m=250, NN trên train144.346; VAT 3×1.500; null train5.000/eval2.000, 20 replicates mỗi họ; Gap chọn2; PCA90 là7/9 chiều giữ96,03%; 322 clustering fits, không tính PCA basis thành clustering fit.
- Grid35: tất cả complete/converged; K-means2 và GMM tied2 được shortlist theo rules trước batch. 140 ô metric của full grid được đọc/format/kiểm tra trong LaTeX.
- Stability: initialization42/43/44; năm resamples4100–4104; C20 validation7.608; GMM full-minority425, prefix5 minority1.071, retention85,41%, Jaccard0,32039. Từng seed pair/resample được sao từ CSV, không fit lại.
- Final model: GMM tied2 seed42, H2 W0 ordered9, ba log1p, frozen train scaler, không PCA inference. Hai gate hoàn tất; execution count1; clustering/scaler/PCA refits0.
- Validation/test: Silhouette0,27176/0,26689; DB1,70565/1,64041; history eta²0,02278/0,02555; minority11,81%/11,88%; negative Silhouette5,90%/6,58%; posterior/entropy được đối chiếu comparison CSVs.
- **Quy ước làm tròn:** raw test DB=1,6404054057; LaTeX ghi1,64041 khi làm tròn năm chữ số. `FINAL_RESEARCH_STATUS.md` và một chỗ factual report ghi1,64040; đây là khác biệt làm tròn/trình bày, không đổi artifact và không overwrite report.
- Test profiles: mean basket median9,667/2,917; expected diversity24,026/6,192; Jaccard0,139/0,292, cùng IQR và context từ official profiles.
- Eligible future baskets: validation19.637 (17.312/2.325), test19.610 (17.271/2.339); test coverage63,40%; không impute11.322 missing baskets.
- Bốn unconditional contrasts validation/test và 40 conditional point estimates kèm CI được đối chiếu `future_pairwise_validation_vs_test.csv`. Conditional table được chuyển trực tiếp từ CSV, đổi reorder từ proportion sang điểm phần trăm.
- Giữ bằng chứng trái chiều: gap CI chứa0 ở test cohorts11–20/21–50/51–99; minority cohort cuối35 khách; point estimate gap cohort cuối đổi dấu giữa validation/test nhưng cả hai CI chứa0.

Không tính lại internal metric từ feature matrices, không đọc test raw payloads để dự đoán lại, không đánh giá lại checkpoint. Việc đọc bảng/summary, đối chiếu số và format bảng là công việc biên soạn, không phải thí nghiệm mới.

## Thay đổi cấu trúc và bảo vệ phạm vi

1. Chương3 đổi heading thành **Tổng quan dữ liệu**; giữ nguyên mô tả dataset, bảng schema, nội dung làm sạch chung, sơ đồ tổng thể và đoạn môi trường dùng chung.
2. Chương4 mới gom EDA clustering, feature construction/preprocessing/selection, experiments, profiles và limitations; thay mô tả bốn biến cũ bằng tiến trình nghiên cứu đã hoàn tất.
3. Chương5 gom nguyên trạng EDA sản phẩm/pairs, transaction preprocessing, methods/results luật, recommendation, demo và constraints hiện có. Chỉ đổi cấp heading khi di chuyển và cập nhật `chap:method` sang `sec:association_eda` ở các đoạn luật liên quan.
4. Bảng preprocessing của chương5 bỏ đúng nhóm hàng clustering cũ; **giữ nguyên byte các hàng association/recommendation**, số liệu và đơn vị. Bảng clustering riêng ghi9 features và split/scaler protocol cuối, không lặp bảng cũ.
5. Chương6 chỉ bổ sung hai subsubsections Customer Clustering dưới kết luận/hướng phát triển; không viết thay kết luận phần khác.
6. Bổ sung ba references trực tiếp phục vụ rarefaction, Hopkins, Gap; references cũ giữ nguyên. Mục tài liệu tham khảo vẫn dùng `thebibliography`; phụ lục dùng `appendix` của template `article`.
7. Thêm đúng hàng AI Huỳnh Minh Triết; hàng Claude/Trần Khánh An và TODO của thành viên khác giữ nguyên.
8. Giữ nguyên documentclass, vntex, trang bìa, danh sách thành viên và style. Chỉ mở rộng `graphicspath` để tìm tài nguyên sẵn có, dùng `clearpage` tại ranh giới chương mới để giữ floats đúng chương.

Audit xác nhận Mở đầu và toàn bộ Cơ sở lý thuyết **giống snapshot nguyên văn** (kể cả references cũ). Nội dung academic luật giống nguyên văn sau chuẩn hóa đúng các reference target cho phép; recommendation, demo, constraints, hướng dẫn tái lập association và kê khai AI của An còn nguyên văn. Không có nội dung demo được thêm.

Không có thao tác ghi do phiên này vào research code, dữ liệu, official/locked artifacts, factual/analysis reports hoặc execution log. Inventory size/mtime ghi nhận một số tệp demo (`src/run_demo.py`, `src/package_hf_demo.py`, tài nguyên trong `src/instacart_mining/demo/static/`, `tests/test_demo.py`) thay đổi trong lúc biên soạn; danh sách tại lần kiểm tra nằm trong audit JSON. Các thay đổi này nằm ngoài các lệnh ghi tài liệu của phiên này; không can thiệp, không rollback và không quy các thay đổi đó cho công việc viết chương. Các nguồn chính thức, dữ liệu và reports trong inventory còn nguyên.

## Kiểm tra LaTeX và hình

- Không có duplicate label, undefined citation hoặc undefined reference khi phân tích tĩnh (ngoại trừ `LastPage` do package sinh, được nhận diện riêng).
- Các `begin/end` environments cân bằng; grid dài và bảng conditional dùng `longtable`; bảng văn bản rộng dùng `tabularx`.
- Ba official PDFs/PNGs đã được mở xem và kiểm tra kích thước, source hashes, nội dung/nhãn. Không chỉnh sửa PDF/PNG. Preview nguồn khoảng300dpi (Full12/tendency) và360dpi (future outcomes); PDF có text/vector, heatmap VAT là nội dung raster trong PDF.
- Hình clustering đặt rộng183mm bằng `makebox` căn giữa trong trang A4 để giữ cỡ chữ gốc nhỏ nhất5pt (colorbar tendency). Nội dung hình nới sang lề cân đối; caption giữ text width của template. Không coi text bounding-box height trong audit là font size.
- Không thể xác nhận page count15–20, float placement, overfull boxes và khả năng đọc của **PDF toàn báo cáo** trước khi compile. Soft budget được xử lý bằng chọn ba figures và chuyển full grids/conditional/per-run results xuống phụ lục.
- Thử gọi `pdflatex` trả exit127, `command not found`. Không có `pdflatex`, `latexmk`, `xelatex`, `lualatex` hoặc `tectonic` trong PATH. Không cài hoặc thay môi trường hệ thống trong phiên này.
- Sau khi reviewer cung cấp đủ tài nguyên và môi trường TeX có `vntex`, biên dịch từ `docs/final_report/` bằng `pdflatex -interaction=nonstopmode -halt-on-error final_report.tex` ít nhất hai lượt để giải quyết references, rồi kiểm tra layout. Đây là lệnh hướng dẫn, chưa có kết quả compile thành công.

## Vấn đề ngoài scope cần chuyển reviewer

Chỉ ghi nhận các vấn đề chạm trực tiếp vào tích hợp; **không thực hiện full review** phần khác.

- Thiếu `img/hcmut.png` (logo template, dùng trên bìa/header) và `fig_rules_benchmark.png` (phần luật). Không tạo hình thay thế, không bỏ bìa hoặc xóa figure của thành viên khác.
- Mở đầu hiện nói đơn Instacart `train` “chỉ dùng để đánh giá gợi ý”, trong khi clustering đã dùng released next basket để future validation/test theo research split. Đoạn này được giữ nguyên vì ngoài phạm vi; reviewer cần đồng bộ mô tả với chương4.
- Mở đầu còn mô tả K-means là thuật toán chính và dùng references tổng quát `chap:method` cho độ phổ biến/lựa chọn sản phẩm. Sau di chuyển, nội dung đó ở chương5; do yêu cầu bảo vệ nguyên văn Mở đầu, các references này chưa sửa. Chúng tồn tại nhưng target ngữ nghĩa cần reviewer cập nhật.
- Đoạn môi trường dùng chung ghi Python3.12.3, NumPy2.5.5, pandas3.1.1 và “mọi thao tác ngẫu nhiên seed42”; official clustering manifests/bundle ghi các versions và nhiều seed khác. Chương4/phụ lục đã ghi đúng phạm vi clustering; đoạn chung giữ nguyên để thành viên phụ trách/reviewer điều chỉnh.
- Đoạn dẫn EDA được di chuyển nguyên trạng sang chương5 vẫn nói “ảnh hưởng trực tiếp đến hai bài toán”; đoạn comment thảo luận chung còn gợi ý luật theo cụm. Chương4 khẳng định hai bài toán độc lập, không thực hiện mining theo cụm; reviewer có thể đồng bộ lời dẫn/comment ngoài phạm vi.
- Cơ sở lý thuyết hiện có K-means/Ward nhưng chưa có mục GMM theo cấu trúc headings. Không thêm hoặc sửa chương2; reviewer quyết định nhu cầu bổ sung lý thuyết cho mô hình cuối.
- Các placeholders của recommendation/demo và kê khai thành viên khác còn nguyên; không phải thiếu sót được phép viết thay trong phiên clustering.
- Sơ đồ tổng thể và constraints chung giữ nguyên. Nhánh trong sơ đồ không có mũi tên cluster→association/recommendation; không vẽ lại hoặc mở rộng shared demo pipeline.

## Thông tin cần người thực hiện xác nhận

- Công cụ/model AI đã dùng ở **các phiên nghiên cứu trước** và mức phân chia công việc implementation/kiểm thử/phân tích giữa người và AI. Hàng kê khai chỉ khẳng định chắc Codex trong phiên biên soạn hiện tại và owner approvals trong locks; không nhận người dùng tự viết toàn bộ code hoặc kiểm tra thủ công mọi kết quả.
- Chấp nhận chính tả/bản dịch tên hai nhóm trong văn bản. Mapping tiếng Anh và cluster IDs giữ đúng final lock; không cần lựa chọn lại mô hình.
- Reviewer cần bổ sung hai hình ngoài scope và chạy compile/visual QA trước nộp. Không yêu cầu chạy lại nghiên cứu để xử lý các limitations đã công bố.

## Tài liệu tham khảo mới đã xác minh

- Hurlbert (1971), *Ecology*52(4):577–586, [DOI10.2307/1934145](https://doi.org/10.2307/1934145): dùng cho ý tưởng rarefaction; chương nêu rõ implementation order-based riêng của nghiên cứu.
- Hopkins & Skellam (1954), *Annals of Botany*18(2):213–227, [DOI10.1093/oxfordjournals.aob.a083391](https://doi.org/10.1093/oxfordjournals.aob.a083391): metadata xác minh từ kết quả publisher; open full page gặp lỗi truy cập. Convention lũy thừa/replications cụ thể lấy từ implementation và artifacts, không gán nguyên văn cho bài gốc.
- Tibshirani, Walther & Hastie (2001), *JRSS B*63(2):411–423, [DOI10.1111/1467-9868.00293](https://doi.org/10.1111/1467-9868.00293): metadata/publisher page đã mở kiểm tra. Dùng năm2001 theo volume/citation của publisher, không dùng ngày số hóa2002 làm năm bài.

## Cập nhật theo yêu cầu all-in-one trên Overleaf

Toàn bộ văn bản, bảng kết quả, công thức, kết luận clustering, kê khai AI, bibliography và phụ lục nằm trực tiếp trong `final_report.tex`; không dùng `input`, `include`, bibliography ngoài hoặc đọc JSON/CSV khi compile. Chỉ cần upload file `.tex` lên Overleaf và chọn pdfLaTeX. Các đường dẫn artifact trong phụ lục là văn bản truy nguồn, không phải dependencies biên dịch.

Đã thêm helper tìm hình và fallback cho bảy figure calls cùng hai vị trí logo. Khi không có hình, PDF hiển thị khung chờ bổ sung; khi có đúng đường dẫn, hình gốc được chèn tự động. Không xóa captions hoặc sửa nội dung academic của phần khác. Các ghi chú reviewer cần thiết được chép thành comment trong `.tex`, không in ra PDF. Các file status/audit/diff chỉ là hồ sơ phụ và không cần upload Overleaf.

Kiểm tra tĩnh bản cập nhật đạt: không external TeX/Bib inputs, không duplicate labels, không undefined references/citations; Mở đầu và Cơ sở lý thuyết nguyên văn. Chưa xác nhận compile/visual QA vì local vẫn thiếu TeX engine. Các nhận định trước về hình thiếu gây chặn compile được thay thế bởi cơ chế fallback này.
