# Nhận diện chữ số viết trong không khí — Air Writing Digit Recognition

Dùng đầu ngón trỏ để viết một chữ số trước webcam, rồi nhấn **`r`** để mô hình dự đoán chữ số **0–9**. Dự án dùng **MediaPipe Hands** để theo dõi bàn tay (*hand tracking*), **OpenCV** để ghi nét lên bảng ảo (*canvas*) và **TensorFlow/Keras** để chạy mô hình **CNN** huấn luyện trên MNIST.

Repo này lưu phiên bản mã ban đầu gồm hai script và model `digit_model.h5`. [Bản demo có ảnh, video và dependency được ghim phiên bản](https://github.com/DuongDuyet2909/air-writing-digit-demo) là repo riêng; không nên coi hai bản là hoàn toàn giống nhau.

## Thành phần

| File | Vai trò |
| --- | --- |
| `air_board_digit.py` | Đọc webcam, theo dõi ngón tay, vẽ nét và nhận diện |
| `train_digit_model.py` | Huấn luyện CNN trên bộ dữ liệu MNIST |
| `digit_model.h5` | Model có sẵn ở định dạng HDF5 |

## Cài đặt trên Windows

Cần webcam và môi trường desktop mở được cửa sổ OpenCV. Bản này **chưa có `requirements.txt`** và chưa lưu cấu hình môi trường đã kiểm thử. Ví dụ dưới đây dùng Python 3.11 và MediaPipe 0.10.21 vì mã gọi API `mp.solutions.hands`; chưa phải cấu hình đã xác minh lại trên máy sạch.

```powershell
git clone https://github.com/DuongDuyet2909/air-writing-digit-recognition.git
cd air-writing-digit-recognition
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install "mediapipe==0.10.21" numpy tensorflow
.\.venv\Scripts\python.exe air_board_digit.py
```

Theo [metadata của MediaPipe 0.10.21 trên PyPI](https://pypi.org/pypi/mediapipe/0.10.21/json), gói này khai báo phụ thuộc `opencv-contrib-python`, cung cấp module `cv2`. Không cần cài thêm một gói OpenCV khác trong cùng môi trường.

Phiên bản TensorFlow/Keras mới có thể ảnh hưởng khả năng nạp model HDF5 cũ. Nếu cần một bản có cấu hình thư viện được ghi rõ, xem repo demo ở liên kết trên.

**Chạy từ thư mục gốc của repo:** script nạp `digit_model.h5` theo thư mục làm việc hiện tại, chưa xác định đường dẫn theo vị trí file Python. Camera mặc định có chỉ số **0**.

## Cách sử dụng

1. Đưa một bàn tay vào khung hình.
2. Tách ngón cái và ngón trỏ, di chuyển ngón trỏ để viết **một chữ số**.
3. Đưa hai đầu ngón lại gần nhau để ngắt nét.
4. Chọn cửa sổ ứng dụng và nhấn phím chữ thường **`r`** để nhận diện.
5. Nhấn **`c`** để xóa bảng trước khi viết chữ số mới; nhấn **`q`** để thoát.

| Thao tác | Ý nghĩa |
| --- | --- |
| Hai đầu ngón cách nhau ít nhất 45 pixel | Vẽ nét |
| Hai đầu ngón cách nhau dưới 45 pixel | Ngắt nét, không nối sang vị trí mới |
| `r` | Nhận diện hình vẽ hiện tại |
| `c` | Xóa bảng và kết quả dự đoán |
| `q` | Thoát |

Nhãn giao diện hiện là tiếng Việt không dấu vì font Hershey của `cv2.putText()` không hỗ trợ đầy đủ tiếng Việt: `DANG VIET` = đang viết, `NGAT NET` = ngắt nét, `KHONG THAY TAY` = chưa phát hiện tay.

## Luồng xử lý

1. Đọc và lật ngang khung hình (*frame*) webcam.
2. MediaPipe tìm landmark **8** (đầu ngón trỏ) và **4** (đầu ngón cái).
3. Nối các vị trí đầu ngón trỏ trên canvas khi không ở chế độ ngắt nét.
4. Khi nhấn `r`, chuyển canvas sang ảnh xám, phân ngưỡng, cắt vùng có nét, thêm đệm vuông, resize về **28 × 28**, rồi chuẩn hóa pixel về **[0, 1]**.
5. Đưa tensor **(1, 28, 28, 1)** vào CNN và dùng `argmax` để chọn lớp có điểm softmax cao nhất.

CNN gồm hai khối Conv2D/MaxPooling2D, một lớp Dense 128 nút dùng ReLU và lớp đầu ra softmax 10 lớp.

## Huấn luyện lại

Không cần huấn luyện để chạy model đi kèm. Nếu muốn huấn luyện lại:

```powershell
.\.venv\Scripts\python.exe train_digit_model.py
```

Script tải MNIST qua Keras khi chưa có cache, huấn luyện **5 epoch** bằng optimizer **Adam** và **ghi đè `digit_model.h5` trong thư mục làm việc hiện tại**. Sao lưu model cũ nếu muốn giữ lại.

## Thuật ngữ

| Thuật ngữ | Ý nghĩa |
| --- | --- |
| Computer Vision | Thị giác máy tính |
| Landmark | Mốc đặc trưng trên bàn tay |
| Canvas | Bảng vẽ ảo lưu nét, tách khỏi ảnh webcam |
| CNN — Convolutional Neural Network | Mạng nơ-ron tích chập phân loại ảnh |
| Preprocessing | Tiền xử lý dữ liệu trước khi đưa vào mô hình |
| Tensor / shape | Mảng dữ liệu nhiều chiều / kích thước của các chiều |
| Inference | Suy luận bằng mô hình đã có trọng số |
| Epoch | Một lượt đi qua toàn bộ dữ liệu huấn luyện |
| Validation / test | Kiểm tra trong quá trình huấn luyện / đánh giá cuối cùng |
| Domain shift | Khác biệt giữa dữ liệu huấn luyện và dữ liệu khi sử dụng |
| Accuracy | Tỷ lệ dự đoán đúng trên một tập dữ liệu xác định |

## Giới hạn cần hiểu

- Chỉ nhận diện từng chữ số; chưa hỗ trợ chữ cái hoặc chuỗi nhiều chữ số.
- Ngưỡng 45 pixel phụ thuộc kích thước khung hình và khoảng cách tới webcam.
- Nét viết qua webcam khác ảnh MNIST (**domain shift**); kết quả trên MNIST không chứng minh độ chính xác air-writing.
- Script dùng tập test MNIST làm validation; cần tách riêng trước khi báo cáo kết quả test độc lập.
- Chưa có tập kiểm thử air-writing hoặc báo cáo độ chính xác webcam.
- Mọi hình vẽ không rỗng đều bị gán một chữ số; chưa có lớp từ chối đầu vào không phù hợp.
- Mã chưa thông báo rõ lỗi camera và chưa bảo đảm dọn tài nguyên trong mọi trường hợp exception.

Tên biến, API, file và lệnh được giữ nguyên để người đọc dễ tra cứu và đối chiếu mã nguồn.
