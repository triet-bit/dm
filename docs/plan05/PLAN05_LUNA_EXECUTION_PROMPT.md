# Copyable prompt — execute Plan05 validation after source-blocker correction

Bạn thực thi Plan05 business validation. Research owner đã duyệt đúng KM k2 và
GMM tied k2 trên native H2 W0. Không clustering fits, không refit preprocessing,
không model/feature/weight/PCA search, không Full12 hoặc association theo cụm.
Không sử dụng research test hoặc thực hiện final test evaluation.

Blocker eval_set đã được audit và sửa:
- artifacts/single/plan05/validation_source_resolution/resolution.json
- authorized_validation_ids.csv trong cùng thư mục:30931 IDs, đúng research-validation;
  research-test overlap0. Verify source hashes trong resolution trước khi chạy.
- Original Instacart eval_set=test KHÔNG phải research-test user split. Nó chỉ final
  basket không được công bố. Không dừng chỉ vì metadata này trong authorized IDs.
- Không đổi user splits hoặc post-hoc gọi subset là independent validation mới.
- Old partial inputs ở h2_business_validation chỉ audit; không reuse không kiểm chứng.

Official sources:
- artifacts/single/plan04a/run/plan05_finalist_shortlist.json (complete,approved=true,
  đúng2 models; kiểm tra evidence_hashes và checkpoint canonical signatures).
- artifacts/single/plan03a/bound/upstream.json, train/validation/sample payload hashes.
- docs/plan05/PLAN05_OFFICIAL_HANDOFF.md và SCHEMA.md; ví dụ experiment.example.json.
- Plan05 Single Representation plan và resolution policy ở trên.
Không lặp repository audit, Plan03/04 runs hoặc history cache generation.

Eligibility đã ghi trước outcome scoring: toàn30931 validation cho profiling; future
basket outcomes chỉ trên authorized validation IDs có eval_set=train và observed
released final basket. Loại khách thiếu outcome khỏi phép đo tương ứng với eligibility
audit; không impute hoặc bỏ khách khỏi toàn bộ profiling. Cùng eligible IDs cho2 model.
Kiểm tra chronology, joins cardinality, reordered flags so prior union, unique baskets.
Không dùng original unreleased basket, không đọc research-test IDs/features/outcomes.
Nguồn raw chung phải lọc authorized IDs trước mọi joins/inspection/outcome calculation.

Từ /home/minhtriet/Codes/dm/dm, dùng .venv. Snapshot không có Git root riêng; không dùng
Git cha để stage/reset/clean. Bắt đầu bằng prepare vào output mới:
```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan05.py prepare-inputs --ids artifacts/single/plan05/validation_source_resolution/authorized_validation_ids.csv --orders data/orders.csv --prior-items data/order_products__prior.csv --final-items data/order_products__train.csv --products data/products.csv --output artifacts/single/plan05/h2_business_validation_v2/inputs/scoped_validation --split validation --chunksize 100000
```
Tạo production experiment.json tại artifacts/single/plan05/h2_business_validation_v2/
theo SCHEMA.md bằng exact verified sources, không copy placeholder/test_spec của example.
Profiles raw table phải đúng validation IDs và giữ original units; frozen upstream đã có
validation.parquet với H2,n_orders. Prior shares từ scoped preparation. Context/profiling
không được đưa vào representation. Không tự gán H2 thành historical R0; nếu runner vẫn
còn alias này, ghi đúng geometry trong publication hoặc sửa nhãn với regression test.

```bash
.venv/bin/python src/run_plan05.py preflight --manifest artifacts/single/plan05/h2_business_validation_v2/experiment.json
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python src/run_plan05.py validation --manifest artifacts/single/plan05/h2_business_validation_v2/experiment.json --output artifacts/single/plan05/h2_business_validation_v2/validation --execute-approved-batch
```
Chuẩn bị manifest, chạy targeted tests/pilot scoring khi cần rồi chủ động thực thi.
Không dừng vì những việc implementation thông thường đã được giao. Nhỏ lỗi kỹ thuật:
sửa trong scope, kiểm thử và resume, không bypass signature/source gate.
Nếu protocol outcome/missing/selection chưa được xác định hoặc có leakage/signature
mismatch thực sự: báo blocker cụ thể trước bước phụ thuộc, không tự bịa quyết định.

Đánh giá input profiling riêng external future validation. Primary outcomes hiện có:
next_basket_size, next_reorder_rate, next_new_product_count, next_gap theo code/plan;
gap ghi nhận bị cap30 không coi là thời gian thực không kiểm duyệt. Báo eligible/excluded
counts, coverage theo model/cluster/n_orders, pooled vs conditional differences/common
support, support counts và uncertainty. Bootstrap500 seed5100 theo protocol, customer
unit, không giả samples độc lập theo order. Không diễn giải outcome thiếu là0.
Theo dõi GMM minority đặc biệt; không kết luận từ overall average hoặc switch rate.

Xuất profiles, future outcomes/conditional tables, eligibility, model comparison,
resource log, manifest/checksums. Cập nhật factual docs/report.md và matching execution-log;
thảo luận report_new.md khoảng2–3 trang, full tables ở phụ lục. Chọn/đề xuất đúng1 final
model dựa bằng chứng validation theo protocol, không chỉ internal Silhouette.
KHÔNG gọi test hoặc tạo test approval giả. Nếu final-lock CLI yêu cầu test_approved=true
trong khi chưa được phép, xuất concrete single-model selection và pending-lock record;
đừng bật flag để vượt gate. Dừng trước final test, bàn giao kết quả và bước lock cần duyệt.
Không tuyên bố external validation cho tất cả khách nếu outcomes chỉ observed subset.
