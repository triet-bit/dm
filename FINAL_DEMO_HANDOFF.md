# Demo hiện hành — Streamlit Customer Atlas

Demo đã được triển khai bằng Streamlit, không còn Gradio hoặc HTTP/HTML UI cũ.
Hướng dẫn và kịch bản trình diễn: docs/demo/README.md.

```bash
uv run --python 3.14.10 --with-requirements requirements-streamlit.txt streamlit run src/streamlit_app.py
```

Mở http://localhost:8501. Source: src/streamlit_app.py;
backend inference: src/instacart_mining/demo/service.py và src/final_bundle_inference.py.
Frozen bundle và artifacts Plan01–final test giữ nguyên. Không dùng research test
để phục vụ demo. Không fit model, scaler hoặc PCA. Chưa deploy online.

Model GMM tied k2 seed42, native H2 W0 ordered9; ba log1p và StandardScaler đã fit
trên train. PCA train Plan02 chỉ hiển thị2D, GMM predict9D. Cluster0 Variety-oriented
Shoppers, cluster1 Routine-oriented Shoppers. Không classification accuracy/ground truth.

Map2000 validation users lấy1000/cluster seeds6100/6101 không đại diện population
share. Tra cứu validation, profile raw-unit vs segment published medians/IQR,
posterior/entropy, live raw-history inference và trajectory5/10/20/full đều có trong UI.
New customers chỉ lưu session; frozen projection giữ nguyên tọa độ khách cũ.
H2 cần>=3 prior orders; history ngắn cảnh báo, trajectory cần>=20. Không future inputs.
Giữ prefix-safe rarefaction/timing/Jaccard và float32 mean-gap semantics upstream.

9 core/UI tests đạt; Ruff/compileall đạt. AppTest xác minh lookup, live inference,
error handling. Chưa browser visual QA: cần kiểm tra trực quan hover/click/pan/zoom,
responsive layout khi mở app. Không cần token HF hoặc training để chạy local.
