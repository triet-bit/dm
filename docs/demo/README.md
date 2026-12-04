# H2 Customer Atlas — Streamlit

Giao diện duy nhất hiện tại là Streamlit; Gradio và Python/HTML server cũ đã được
xóa. Không sửa frozen bundle hoặc artifacts nghiên cứu. Chưa deploy online.

## Chuẩn bị trên máy mới

Làm theo [hướng dẫn tại README gốc](../../README.md#demo-streamlit--hướng-dẫn-cho-thành-viên-nhóm):
clone branch `transfer/new-machine-20261130`, tải gói runtime khoảng 26,5 MB từ
[Hugging Face public](https://huggingface.co/datasets/triet-bit/instacart-demo-artifacts),
kiểm tra SHA256 và giải nén tại root repo để có `artifacts/` ngang cấp `src/`.
Không cần tải CSV gốc hoặc chạy lại pipeline nghiên cứu.

## Chạy demo

Từ thư mục dự án:
```bash
uv run --python 3.14.10 --with-requirements requirements-streamlit.txt streamlit run src/streamlit_app.py
```

Mở **http://localhost:8501**. Ctrl+C để dừng. Tooling environment riêng, không thay
requirements.lock.txt hoặc research .venv. Nếu chọn virtualenv riêng, cài requirements-streamlit.txt rồi chạy `python -m streamlit`.
Không có token/API key cần thiết. Không training hoặc GPU.

## Trình diễn

1. Map 2.000 validation points (1.000/cluster, mẫu visualization phân tầng 1:1, không
   đại diện tỷ trọng cụm thật). GMM predict trong 9D H2; PCA 2D chỉ để hiển thị.
   Click legend để ẩn/hiện từng phân khúc.
2. Click một điểm hoặc tra cứu ID trong 30.931 khách validation. Unknown/research-test
   ID bị từ chối.
3. Hồ sơ khách: phân khúc, max posterior và bảng 9 feature của khách so với
   median [Q1–Q3] validation của phân khúc.
4. Mở “Thêm khách hàng mới…” → “Nạp ví dụ validation thật” → “Tính H2 & dự đoán”.
   Có thể sửa JSON hoặc nhập file. Cần >=3 prior orders; input sai bị từ chối.
   Khách mới chỉ lưu trong session, không ghi data/ hoặc artifacts.
5. Ghi chú phương pháp nằm trong mục “Ghi chú phương pháp” cuối trang.

## Kiểm thử

Trong environment có Streamlit:
```bash
uv run --python 3.14.10 --with-requirements requirements-streamlit.txt python -m pytest -q tests/test_streamlit_demo.py tests/test_demo.py
.venv/bin/python -m ruff check src tests
.venv/bin/python -m compileall -q src
```

9 tests đạt: raw-history/official prediction equivalence, map immutability, invalid
inputs/short history và Streamlit AppTest lookup/live inference/error handling.
Browser visual QA chưa thực hiện vì môi trường không có browser; AppTest không
thay thế kiểm tra trực quan hover/click/zoom/responsive layout.

Sources: src/streamlit_app.py và src/instacart_mining/demo/service.py.
Bundle: artifacts/single/final_stage_v1/inference_bundle/.
Data: validation-only map/raw features/profiles và verified C20 history cache.
Không cần mở research test hoặc thay đổi final model.

HTTP smoke: Streamlit root200 và /_stcore/health=ok đạt trên127.0.0.1:8501; preview server đã dừng sau QA.
