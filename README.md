# Instacart Customer Shopping Mining

Dự án khai phá dữ liệu giỏ hàng Instacart (Bài tập lớn môn Data Mining). Dự án tập trung vào phân tích hành vi mua sắm của khách hàng, phân cụm khách hàng và khai phá các luật kết hợp sản phẩm.

## 1. Mục tiêu chính

- **Customer Clustering:** Phân nhóm khách hàng dựa trên hành vi mua sắm (tần suất mua, quy mô giỏ hàng, độ đa dạng sản phẩm).
- **Association Rules Mining:** Khai phá tập mục phổ biến và luật kết hợp giữa các sản phẩm (so sánh hiệu năng và kết quả giữa Apriori và FP-Growth).
- **EDA & Insights:** Khảo sát toàn diện đặc trưng hành vi và cấu trúc tập dữ liệu Instacart (~37,3 triệu bản ghi, 206.209 khách hàng).

## 2. Cấu trúc thư mục

```text
├── config/              # Cấu hình dự án (project.toml)
├── data/                # Dữ liệu CSV Instacart (orders, products, aisles, departments...)
├── docs/                # Tài liệu, phân công và báo cáo
│   ├── figures/         # Biểu đồ và hình ảnh trực quan hóa
│   ├── report.md        # Báo cáo số liệu thực nghiệm EDA
│   └── task-assign.md   # Bảng phân công nhiệm vụ thành viên
├── src/                 # Mã nguồn chính
│   ├── analysis.py      # Script chạy EDA tổng thể
│   ├── figures_paper.py # Script tái tạo biểu đồ học thuật
│   └── instacart_mining/# Package xử lý dữ liệu, feature, model và đánh giá
├── tests/               # Unit test với pytest
├── requirements.txt     # Thư viện phục vụ chạy ứng dụng
└── requirements-dev.txt # Thư viện cho test và lint
```

## 3. Cài đặt và Chạy

Yêu cầu môi trường **Python 3.11+**.

```bash
# 1. Khởi tạo và kích hoạt virtual environment
python -m venv .venv
source .venv/bin/activate

# 2. Cài đặt dependencies phát triển
pip install --upgrade pip
pip install -r requirements-dev.txt

# 3. Chạy phân tích EDA
python src/analysis.py

# 4. Kiểm tra code style và unit test
python -m pytest
python -m ruff check src tests
```

## 4. Tài liệu tham khảo

- Báo cáo số liệu chi tiết: [`docs/report.md`](docs/report.md)
- Kế hoạch phân công công việc: [`docs/task-assign.md`](docs/task-assign.md)

## Demo Streamlit — hướng dẫn cho thành viên nhóm

Demo dùng model đã huấn luyện để hiển thị bản đồ khách hàng, tra cứu customer ID,
so sánh profile phân khúc và dự đoán từ lịch sử mua sắm mới. Không cần training,
GPU, API key hoặc các CSV gốc trong `data/`.

### 1. Lấy đúng branch

```bash
git clone -b transfer/new-machine-20261130 https://github.com/triet-bit/dm.git
cd dm
```

Nếu đã clone repo, lưu các thay đổi đang làm trước khi chuyển branch:

```bash
git fetch origin
git switch transfer/new-machine-20261130
git pull --ff-only
```

### 2. Tải và giải nén artifacts

Artifacts không nằm trên GitHub. Tải hai file từ
[Hugging Face public: triet-bit/instacart-demo-artifacts](https://huggingface.co/datasets/triet-bit/instacart-demo-artifacts/tree/main):

- [dm-demo-artifacts-20261130.tar.gz](https://huggingface.co/datasets/triet-bit/instacart-demo-artifacts/resolve/main/dm-demo-artifacts-20261130.tar.gz?download=true) — khoảng 26,5 MB.
- [dm-demo-artifacts-20261130.tar.gz.sha256](https://huggingface.co/datasets/triet-bit/instacart-demo-artifacts/resolve/main/dm-demo-artifacts-20261130.tar.gz.sha256?download=true).

Đặt cả hai file vào thư mục `dm/` vừa clone. Không cần tài khoản Hugging Face.
Dùng bản clone mới; nếu đã có artifacts nghiên cứu khác, giải nén vào một bản clone
riêng để tránh ghi đè. Chạy các lệnh sau từ thư mục có `README.md`:

```bash
python -c "import hashlib,pathlib; p=pathlib.Path('dm-demo-artifacts-20261130.tar.gz'); expected=pathlib.Path(str(p)+'.sha256').read_text().split()[0]; assert hashlib.sha256(p.read_bytes()).hexdigest()==expected, 'SHA256 mismatch'; print('SHA256 OK')"
python -m tarfile -e dm-demo-artifacts-20261130.tar.gz .
```

Trên Linux/macOS, nếu lệnh Python là `python3`, thay `python` bằng `python3`.
Sau giải nén, cấu trúc phải là:

```text
dm/
├── artifacts/
│   └── single/
│       ├── final_stage_v1/inference_bundle/
│       ├── plan03a/bound/validation.parquet
│       ├── plan04a/history/
│       └── plan05/h2_business_validation_v2/
├── src/streamlit_app.py
└── requirements-streamlit.txt
```

Đây là gói runtime đủ cho demo, không phải toàn bộ artifacts nghiên cứu 2,8 GB.
Giữ nguyên nội dung bundle, kể cả file bytecode được metadata kiểm tra checksum.

### 3. Cài môi trường và chạy

Demo dùng **Python 3.14.10** và dependencies đã chốt trong
`requirements-streamlit.txt` / `requirements.lock.txt`, khác với yêu cầu Python
3.11+ chung của code phân tích. Ưu tiên đúng phiên bản để đọc model đã lưu.

**Cách A — dùng uv:** Cài [uv theo hướng dẫn chính thức](https://docs.astral.sh/uv/getting-started/installation/), rồi chạy từ root repo:

```bash
uv run --python 3.14.10 --with-requirements requirements-streamlit.txt streamlit run src/streamlit_app.py
```

`uv` chuẩn bị Python và môi trường riêng khi cần. Lần đầu cần Internet để tải
Python/dependencies.

**Cách B — đã có Python 3.14.10:** Kiểm tra phiên bản, rồi tạo môi trường riêng:

```bash
python --version
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-streamlit.txt
.\.venv\Scripts\python.exe -m streamlit run src/streamlit_app.py
```

Linux/macOS:

```bash
.venv/bin/python -m pip install -r requirements-streamlit.txt
.venv/bin/python -m streamlit run src/streamlit_app.py
```

### 4. Mở giao diện

Mở **http://localhost:8501**; nhấn `Ctrl+C` trong terminal để dừng.

- Hover/click các điểm trên bản đồ, lọc phân khúc hoặc tra cứu ID validation.
- Mở “Thêm khách hàng mới từ raw order history”, chọn “Nạp ví dụ validation thật”,
  rồi chọn “Tính H2 & dự đoán” để thử nhanh.
- Khách đủ lịch sử có các view 5/10/20/full để so sánh.

Nếu báo thiếu `metadata.json` hoặc file Parquet, kiểm tra đã giải nén `artifacts/`
ngang cấp `src/`. Nếu cổng 8501 đang bận, thêm `--server.port 8502` vào lệnh chạy
và mở http://localhost:8502.

Chi tiết thao tác và giới hạn dữ liệu: [docs/demo/README.md](docs/demo/README.md).
Frozen model/scaler/PCA giữ nguyên; demo không truy vấn research test.
