# Chuyển đồ án sang máy mới

Gói này giữ nguyên data/, artifacts/, code, tests, config và tài liệu của dự án.
Loại khỏi gói: .venv/, .git/, core dump, data.zip trùng dữ liệu, Python/tool caches,
và các thư mục môi trường máy chủ .aws/.agents/.codex. Không xóa các mục này trên
máy nguồn khi đóng gói. Gói không mang theo lịch sử Git.

## Giải nén và kiểm tra

Giữ file .sha256 bên cạnh archive, chạy từ thư mục chứa cả hai:

```bash
sha256sum -c dm-transfer-20261129.tar.zst.sha256
mkdir instacart-transfer
cd instacart-transfer
tar --zstd -xf ../dm-transfer-20261129.tar.zst
cd dm
python3 verify_transfer.py
```

Nếu tên file tải xuống thay đổi, cập nhật tên trong lệnh checksum tương ứng.
Máy giải nén cần tar và zstd. Các lệnh trên dành cho Linux; trên hệ điều hành khác
cần công cụ giải nén tar.zst tương ứng.

## Khôi phục môi trường

Phiên bản thực tế khi xuất: CPython3.14.10, Linux x86_64. Toàn bộ phiên bản package
được chốt trong requirements.lock.txt và migration_environment.json. Để giảm rủi
ro tương thích pickle/joblib, ưu tiên đúng Python và các phiên bản package này.
Không sao chép .venv cũ. Không chuyển sang Python3.12 trong lần chuyển máy này.

```bash
python3.14 --version  # nên là3.14.10
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python verify_transfer.py --check-env
python -m pytest -q
python -m ruff check src tests
```

Lock này là bản chụp môi trường nguồn, không phải wheelhouse offline. Máy mới cần
truy cập nơi cung cấp đúng các package/version. Nếu package không có cho nền tảng
mới, dừng để xử lý tương thích thay vì tự nâng/hạ phiên bản rồi dùng model cũ.
Version match giảm rủi ro nhưng không bảo đảm tái lập bitwise giữa mọi CPU/OS/BLAS.

Chỉ joblib.load() artifact từ gói đáng tin cậy do chính dự án này xuất.

## Tiếp tục nghiên cứu

Đọc READY_TO_RUN.md, docs/report.md, docs/report_new.md và docs/plans/ để biết
trạng thái các plan. Không chạy lại pipeline clustering nếu chỉ cần xem báo cáo
hoặc đọc artifact. Một số manifest lưu đường dẫn tuyệt đối/provenance máy nguồn;
chúng được giữ nguyên để không phá hash. Nếu runner từ chối đường dẫn ở máy mới,
kiểm tra portability và tạo adapter/config riêng; không sửa artifact đã khóa.

TRANSFER_MANIFEST.json liệt kê SHA256 và kích thước từng file được chuyển.
verify_transfer.py kiểm tra payload mà không thay đổi file. Archive được kiểm
tra stream từng member và checksum trên máy nguồn sau khi nén.
