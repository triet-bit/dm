# Runner Tier 1 và tái sử dụng checkpoint pilot

Runner: `src/run_full12_weighting_tier1.py`.
Input đã khóa: `artifacts/full12_feature_weighting/pilot/`.
Output mới: `artifacts/full12_feature_weighting/tier1/`.

## Phạm vi

Runner thực hiện đúng manifest 760 lượt canonical: 714 K-means và 46 GMM.
10 lượt pilot được tham chiếu từ thư mục gốc; không sao chép model hoặc sửa
chữ ký producer. Khi chưa có fit Tier 1 mới, số lượt còn lại là 750.
Không chạy Tier 2, Tier 3 hoặc đánh giá validation/test.

Inner-fit gồm 115.476 khách, inner-screen 28.870 khách; mẫu scoring 5.000
khách cố định. Feature, E3, StandardScaler, weights, seed, k, covariance và
hyperparameter lấy từ specification/manifest pilot. Runner không fit lại
scaler, không tính lại feature prior hoặc prefix cache.

## Chế độ chạy

Mặc định là `prepare`; không có fit clustering trong chế độ này.

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python src/run_full12_weighting_tier1.py --mode prepare
```

Kiểm tra nhánh resume thật khi cả hai hàm estimator.fit bị khóa:

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python src/run_full12_weighting_tier1.py --mode verify-resume
```

Sau khi được chấp thuận chạy batch, dùng lệnh sau. **Lệnh này chưa được chạy
trên dữ liệu nghiên cứu trong bước hoàn thiện runner.**

```bash
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python src/run_full12_weighting_tier1.py --mode run
```

Chạy lại cùng lệnh `--mode run` để tiếp tục sau gián đoạn. Runner kiểm tra
checkpoint đã hoàn tất trước khi gọi fit. Checkpoint thiếu marker được xem
là chưa hoàn tất. Checkpoint sai hash, khác protocol hoặc không hội tụ sẽ
chặn batch; không tự fit đè hay bỏ qua. Lỗi có `failure.json` cũng chặn lần
khởi chạy tiếp theo cho đến khi có quyết định xử lý.
K-means chạm giới hạn max_iter được giữ lại với cờ iteration_limit_reached
và chặn completion để review; không mặc định coi trường hợp đó là hội tụ.

## Điều kiện tương thích

Preflight đối soát hash nguồn, output cache, phiên bản dependency, IDs và thứ
tự hàng. Runner tái dựng inner split từ official train và seed42, xác nhận
ma trận scoring đúng subset, tham số scaler đúng inner-fit và cả ba ma trận
đúng transform của feature raw. Canonical key phải khớp manifest pilot.

Hash script pilot cũ bao gồm phần xuất báo cáo. Vì phần này đã được sửa sau
fit, runner mới dùng một audit tương thích tường minh thay vì ghi lại hash cũ:

- Kiểm tra chữ ký input/phiên bản của producer và hash mọi payload.
- Kiểm tra lớp estimator, số chiều và toàn bộ tham số trong canonical key.
- Predict lại toàn bộ inner-screen, đối chiếu với nhãn đã lưu.
- Tính lại Silhouette và DBI trên native, R0 và R1; đối chiếu với metric pilot
  bằng rtol=1e-10, atol=1e-12. Không fit estimator trong audit.
- Ghi hash checkpoint producer và numerical protocol của consumer vào
  `pilot_compatibility.json`. Nhánh resume kiểm tra lại các hash này.

Fingerprint numerical code gồm engine, định nghĩa feature/weights và các hàm
fit/scoring/checkpoint dùng chung. Nó không bao gồm phần xuất summary của pilot.
Nếu numerical code đổi trước fit Tier 1 đầu tiên, lần chuẩn bị mới phải audit
lại và lưu lịch sử chuẩn bị cũ. Sau khi có checkpoint Tier 1 mới, thay đổi
protocol bị từ chối; không tự di chuyển artifact sang protocol mới.

## Thực thi và ngân sách

- Representation-first: mọi k/covariance dùng cùng cột, weights và IDs được
  xếp cùng worker. Full12 W0 chạy trước để có nhãn đối chứng cùng k.
- Mỗi worker chuẩn bị weighted views một lần từ ma trận đã chuẩn hóa; không
  transform hoặc scale lại. Một native distance matrix dùng cho mọi lượt mới
  trong biểu diễn đó, sau đó đóng mmap và xóa cache tạm.
- R0/R1 tái sử dụng cache đã kiểm tra của pilot. Chỉ một worker hoạt động;
  BLAS một thread, OpenMP tối đa bốn thread. File lock chặn hai batch cùng ghi.
- Trần distance cache 2 GiB. Parent lấy mẫu RSS toàn cây tiến trình mỗi 0,25
  giây và kết thúc worker nếu quan sát thấy vượt 60% RAM hệ thống. Đây là
  kiểm tra theo chu kỳ, không bảo đảm không có spike giữa hai lần lấy mẫu.
- Cộng dồn thời gian batch qua các lần resume vào ngân sách bốn giờ, trừ
  thời gian preflight/model phase pilot đã đo. Thời gian lập trình/test và
  các lần audit độc lập không thuộc đồng hồ batch. Hết ngân sách thì dừng,
  giữ checkpoint và báo lỗi; không giảm grid, n_init, số khách hay dtype.

## Artifact

| File | Nội dung |
|---|---|
| `experiment_manifest.json` | 760 canonical runs, chữ ký, nguồn checkpoint và trạng thái |
| `fit_ledger.csv` | Trạng thái từng lượt, phân biệt pilot và Tier 1 mới |
| `pilot_compatibility.json` | Audit tương thích và chữ ký producer gốc |
| `resume_verification.json` | Kết quả thử resume với cả hai hàm fit bị khóa |
| `metrics.csv` | Metric của các lượt đã hoàn tất, gồm 10 pilot tham chiếu |
| `runs/<run_id>/` | Model, nhãn, metric và checkpoint của các lượt fit mới |
| `jobs/` | Job, log và chi phí cache theo representation khi chạy batch |
| `execution_state.json` | Thời gian cộng dồn, RSS và trạng thái khi chạy batch |
| `preparation_history/` | Các audit/manifest chuẩn bị được thay thế trước batch |

Native/R0/R1 metric và nhãn được lưu để phân tích tiếp. Các bảng common-pair,
PCA nội nhóm, đóng góp feature, profiling và hình tổng hợp thuộc bước phân tích
kết quả; việc tạo các bảng đó không cần fit lại các model đã hoàn tất.
