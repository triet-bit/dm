# Phân khúc khách hàng và gợi ý mua kèm trên dữ liệu Instacart

## 1. Tổng quan đề tài

Đề tài nghiên cứu hành vi mua sắm của khách hàng trên bộ dữ liệu **Instacart Market Basket Analysis**. Dữ liệu lưu các đơn hàng tạp hóa theo thời gian, kèm thông tin về sản phẩm, quầy hàng và ngành hàng. Lịch sử nhiều đơn của mỗi khách cho phép khảo sát cả thói quen mua sắm cá nhân lẫn mối liên hệ giữa các sản phẩm trong giỏ.

Nhóm tập trung trả lời hai câu hỏi:

- Có thể nhận diện những phân khúc khách hàng nào dựa trên hồ sơ mua sắm được tổng hợp từ lịch sử đặt hàng?
- Những sản phẩm nào thường được mua cùng nhau, và có thể dùng mối liên hệ đó để gợi ý mua kèm cho giỏ hàng hiện tại như thế nào?

**Phạm vi bài tập lớn.** Nhóm thực hiện hai mảng là phân khúc khách hàng bằng **phân cụm** và gợi ý sản phẩm mua kèm bằng **luật kết hợp**. Mảng dự đoán sản phẩm mua lại ở đơn kế tiếp trong đề cương ban đầu nằm ngoài phạm vi bài tập lớn. Tỷ lệ mua lại trong lịch sử vẫn có thể dùng làm thuộc tính mô tả hành vi khách hàng.

## 2. Mô tả bộ dữ liệu

Bộ dữ liệu **Instacart Market Basket Analysis** được công bố cho một cuộc thi trên Kaggle. Bài toán gốc của cuộc thi là dự đoán những sản phẩm khách đã từng mua sẽ xuất hiện lại trong đơn tiếp theo.

Dữ liệu chứa lịch sử mua hàng đã được ẩn danh. Phiên bản Kaggle dùng trong đề tài gồm sáu tệp CSV nguồn liên kết với nhau, có tổng dung lượng khoảng 713 MB.

| Tệp | Nội dung |
| --- | --- |
| `orders.csv` | Thông tin đơn hàng và thứ tự của đơn trong lịch sử mua sắm của khách |
| `order_products__prior.csv` | Danh sách sản phẩm trong các đơn hàng trước đó |
| `order_products__train.csv` | Danh sách sản phẩm trong các đơn thuộc tập `train` của bộ dữ liệu gốc |
| `products.csv` | Tên sản phẩm, mã quầy hàng và mã ngành hàng |
| `aisles.csv` | Tên các quầy hàng |
| `departments.csv` | Tên các ngành hàng |

Mối liên hệ giữa các cấp dữ liệu:

```text
Khách hàng
   ↓
Đơn hàng
   ↓
Chi tiết sản phẩm trong đơn
   ↓
Sản phẩm
   ├── Quầy hàng
   └── Ngành hàng
```

Lịch sử mua sắm ghi lại thứ tự đặt hàng của mỗi khách, ngày trong tuần, giờ đặt và số ngày kể từ đơn trước. Mỗi dòng sản phẩm trong đơn còn cho biết khách đã từng mua sản phẩm đó hay chưa.

Từ dữ liệu này, nhóm có thể phân tích tần suất mua sắm ở cấp khách hàng, kích thước giỏ ở cấp đơn hàng, mức độ phổ biến và tỷ lệ mua lại ở cấp sản phẩm, cũng như những món thường xuất hiện cùng nhau ở cấp giỏ hàng. Nhóm dùng các đơn lịch sử trong tập `prior` để xây dựng hồ sơ khách hàng và khai phá luật kết hợp. Chương Phương pháp nghiên cứu sẽ trình bày bảng 14 dòng minh họa cách chuẩn bị dữ liệu và báo cáo riêng quy mô thực tế dùng cho từng thực nghiệm.

[Nguồn dữ liệu Instacart trên Kaggle](https://www.kaggle.com/datasets/psparks/instacart-market-basket-analysis)

## 3. Mục tiêu khai phá dữ liệu

**Giải trình lựa chọn phương pháp.** Trong phần Phương pháp nghiên cứu, nhóm giải thích vì sao chọn phân cụm để khám phá các nhóm khách hàng theo hành vi và vì sao chọn luật kết hợp để gợi ý mua kèm từ giỏ hiện tại. Nhóm sẽ chốt thuật toán cụ thể sau khi xem xét đặc điểm dữ liệu và yêu cầu của từng mảng. Với mỗi thuật toán được chọn, nhóm đối chiếu ít nhất một phương án khả thi khác, nêu ưu điểm, hạn chế và lý do phương án đó kém phù hợp hơn với mục tiêu của đề tài. Nhóm dùng quan sát từ dữ liệu hoặc kết quả thực nghiệm để minh chứng cho lập luận.

- **Phân cụm:** xem xét mức độ phù hợp với hình dạng và độ tách biệt của các cụm, độ ổn định của kết quả, khả năng giải thích và cách gán cụm cho khách có lịch sử mua sắm trên Streamlit.
- **Luật kết hợp:** xem xét quy mô và độ thưa của dữ liệu giỏ hàng, thời gian và bộ nhớ cần để khai phá luật, khả năng giải thích gợi ý và chất lượng gợi ý trên các giỏ giữ riêng.

### 3.1. Phân cụm khách hàng

Nhóm tổng hợp lịch sử mua thành hồ sơ mua sắm cho từng khách. Mỗi dòng dữ liệu đại diện cho một hồ sơ. Các thuộc tính dự kiến gồm số ngày trung bình giữa hai đơn, kích thước giỏ trung bình, số sản phẩm khác nhau đã mua và tỷ lệ mua lại. Bước EDA hiện có đã tính các thuộc tính này và dùng PCA để minh họa nhóm khách theo phân vị. Nhóm sẽ chọn cách tiền xử lý thuộc tính và thuật toán phân cụm phù hợp để thử nghiệm.

Nhóm sẽ thử các cấu hình của thuật toán, đánh giá độ tách biệt và độ ổn định của phân cụm, đồng thời kiểm tra kết quả thay đổi ra sao khi lần lượt bỏ từng thuộc tính. Hồ sơ của các cụm sẽ giúp giải thích vì sao khách có các chỉ số đầu vào cụ thể được gán vào một phân khúc.

### 3.2. Khai phá luật kết hợp và gợi ý mua kèm

Nhóm xem mỗi đơn hàng là một giỏ sản phẩm. EDA hiện có đã thống kê các cặp trong 300 sản phẩm phổ biến. Nhóm sẽ chọn thuật toán khai phá phù hợp để tìm các luật mua cùng nhau và mô tả luật bằng độ hỗ trợ (*support*), độ tin cậy (*confidence*) và độ nâng (*lift*).

Khi người dùng nhập giỏ hàng hiện tại, hệ thống tìm các luật có vế trái nằm trong giỏ và gợi ý những sản phẩm ở vế phải mà giỏ chưa có. Để đánh giá, nhóm giữ riêng một tập giỏ trước khi khai phá luật. Với mỗi giỏ đánh giá đủ sản phẩm, nhóm ẩn một món, dùng phần còn lại làm đầu vào và kiểm tra món bị ẩn có xuất hiện trong danh sách gợi ý hay không. Nhóm dùng cùng tập giỏ và cùng số lượng gợi ý khi so sánh với cách xếp hạng theo độ phổ biến tính từ tập khai phá.

## 4. Kết quả dự kiến

Nhóm bàn giao hồ sơ các phân khúc khách hàng, bộ luật kết hợp sản phẩm và kết quả đánh giá của hai mảng. Báo cáo giải thích cách tạo ra từng kết quả, ý nghĩa của các chỉ số đánh giá và giới hạn khi áp dụng.

Ứng dụng minh họa trên **Streamlit** gồm hai thẻ:

- **Phân khúc khách hàng.** Người dùng nhập các chỉ số được tổng hợp từ lịch sử mua của một khách. Ứng dụng nạp bộ tiền xử lý và mô hình phân cụm đã lưu, sau đó hiển thị cụm được gán cùng đặc điểm của cụm.
- **Gợi ý mua kèm.** Người dùng chọn các sản phẩm trong giỏ hiện tại. Ứng dụng nạp bảng luật, hiển thị các món mua kèm được gợi ý và luật tương ứng.

## 5. Phân công nhóm

| Thành viên | Phần kỹ thuật | Phần viết riêng |
| --- | --- | --- |
| **Thành viên 1** | Phụ trách phân cụm khách hàng và xây dựng cả hai thẻ Streamlit. Tích hợp mô hình phân cụm và hàm gợi ý vào ứng dụng. | Phụ trách phần trình bày demo Streamlit trong báo cáo. |
| **Thành viên 2** | Cùng thành viên 3 làm mảng luật kết hợp, tập trung chuẩn bị dữ liệu giỏ hàng, khai phá luật và ghi lại kết quả khai phá. | Viết **Mở đầu** và **Cơ sở lý thuyết**. |
| **Thành viên 3** | Cùng thành viên 2 làm mảng luật kết hợp, tập trung xây dựng cách gợi ý từ luật và đánh giá chất lượng gợi ý. | Tham gia các phần viết chung. |

Cả ba thành viên cùng viết **Phương pháp nghiên cứu**, **Kết quả và thảo luận**, và **Kết luận**. Hai thành viên phụ trách luật kết hợp bàn giao bảng luật và hàm gợi ý cho thành viên 1 để tích hợp vào Streamlit.
