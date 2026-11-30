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

1. Map2.000 validation points,1.000/cluster: đây là mẫu visualization phân tầng1:1,
   không đại diện tỷ trọng cụm thật. H2 gồm9 feature; GMM predict trong9D; hai PC
   chỉ hiển thị khoảng44,6% phương sai train.
2. Hover để xem raw features/posterior, click chọn điểm; Plotly toolbar để pan/zoom.
   Có filter segment và max posterior<0,8 (chỉ filter hiển thị, không selection threshold).
3. Tra cứu ID trong30.931 khách validation. Unknown/research-test ID bị từ chối.
   Khách ngoài sample được infer và highlight, không sửa tọa độ của điểm cũ.
4. Profile hiển thị median[Q1–Q3] published validation của segment so raw customer
   values. Posterior/entropy là mixture responsibility, không classification accuracy.
5. Khách có>=20 prior orders: chọn view5/10/20/full. Mỗi view dùng cùng frozen
   pipeline/model/PCA; full history là reference, không ground truth.
6. Mở “Thêm khách hàng mới…” → “Nạp ví dụ validation thật” → “Tính H2 & dự đoán”.
   Có thể chỉnh JSON hoặc import file. Cần>=3 prior orders; từ chối gap sai, duplicates,
   ngày/giờ invalid hoặc future order. Prefix rarefaction/timing/Jaccard chỉ dùng đúng
   prefix. Mean gap giữ float32 semantics upstream. History ngắn hiển thị cảnh báo.
7. JSON export giữ kết quả inference và trajectory. Khách mới chỉ lưu trong session,
   không ghi data/ hoặc artifacts. Không association mining, không fit/refit.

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
