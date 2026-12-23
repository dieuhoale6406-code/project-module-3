# Pipeline tiền xử lý dữ liệu

Phạm vi của tài liệu là bản xuất CSV thăm dò v1. Khi so sánh các mô hình, bắt đầu từ các dòng xe thô và học các bước tiền xử lý trên phần train của từng fold. Không dùng các CSV đã fit trên toàn bộ train để chia CV tiếp.

## Nơi chỉnh mã

| Việc cần sửa | Mã Python | Notebook chạy thử |
|---|---|---|
| Các biến theo km, dung tích và xuất xứ | [add_features](../../src/features.py) | [Tạo biến](feature_engineering.ipynb) |
| Chia nhóm | [split_by_car](../../src/splitting.py) | Cả hai notebook tiền xử lý |
| Xem cờ IQR, điền thiếu, mã hóa cho CSV | [inspect_outliers và encode_export_frames](build_processor.py) | [Tiền xử lý thăm dò](preprocessing_for_feature_importance.ipynb) và [xuất CSV](preprocessing.ipynb) |
| Rừng thăm dò, gom độ quan trọng theo biến và danh sách 16 biến | [rank_features và SELECTED_COLUMNS](../../src/feature_selection.py) | [Xếp hạng trên train](feature_selection.ipynb) |

Thứ tự chạy từ dữ liệu gộp là tạo biến, tiền xử lý thăm dò, xếp hạng trên train, rồi xuất CSV. Danh sách 16 biến được khai báo thủ công. Việc loại dòng theo cờ IQR vẫn nằm ở từng notebook để có thể đối chiếu phương án giữ lại các xe hợp lệ. Các file `random_forest_feature_importance_metrics.*` và `feature_importance_27_attributes.csv` là kết quả cũ, không được cập nhật khi chạy lại quy trình này.


## Luồng xử lý

```mermaid
flowchart TD
    A["cars_with_engineered_features.csv"] --> B["Chọn 18 cột theo yêu cầu"]
    B --> C["Chuẩn hóa văn bản, chưa điền null"]
    C --> D["Lưu cars_with_feature_selection.csv"]
    D --> E["GroupShuffleSplit theo group_id: gần 80/20"]
    E --> F["Train: tính IQR, xem boxplot và các điểm outlier"]
    F --> G["Xóa hàng outlier khỏi train"]
    E --> H["Test được giữ nguyên"]
    G --> I["Median imputation + unknown labels"]
    H --> I
    I --> J["One-Hot và Frequency Encoding"]
    J --> K["Lưu X_train, X_test, Y_train, Y_test và artifacts"]
```

## 1. Chọn cột và chuẩn hóa văn bản

Từ dataset nguồn, giữ các cột:

`brand`, `year`, `fuel`, `body_type`, `model`, `engine_l`, `km`, `seats`, `transmission`, `drivetrain`, `engine_category`, `origin`, `color`, `km_category`, `is_imported`, `city`, `price_vnd`, `group_id`.

Notebook áp dụng `normalize_text_columns` trong [`build_processor.py`](build_processor.py): viết chữ thường, bỏ ký tự đặc biệt bằng cách đổi chúng thành khoảng trắng, thu gọn nhiều khoảng trắng thành một dấu cách và bỏ khoảng trắng đầu/cuối. Giá trị thiếu được giữ nguyên ở bước này. Kết quả 18 cột được lưu tại `data/processed/cars_with_feature_selection.csv`; file này vẫn có `group_id` để phục vụ chia nhóm.

## 2. Chia train/test

Dùng `GroupShuffleSplit(test_size=0.2, random_state=42)` với `group_id`. Cách chia này giữ toàn bộ tin cùng nhóm xe ở một tập, tránh để cùng một nhóm xuất hiện cả ở train và test.

Với dataset hiện tại có 3.454 hàng:

| Tập | Trước lọc IQR | Sau lọc IQR |
|---|---:|---:|
| Train | 2.760 | 2.269 |
| Test | 694 | 694 |

Tỷ lệ theo số hàng là 79,9%/20,1%. Test được giữ nguyên, không dùng để tính ngưỡng IQR hay fit imputer/encoder.

## 3. Boxplot và lọc outlier

Boxplot được vẽ cho các cột số trong train, gồm `year`, `engine_l`, `km`, `seats` và `price_vnd`. `is_imported` được xem là biến phân loại 0/1 nên không đưa vào tính IQR. `new_price_vnd` không nằm trong danh sách cột và không được dùng.

Với mỗi cột số, notebook tính:

- `IQR = Q3 - Q1`
- Ngưỡng dưới `= Q1 - 1.5 × IQR`
- Ngưỡng trên `= Q3 + 1.5 × IQR`

Notebook hiển thị bảng ngưỡng, từng điểm vượt ngưỡng và boxplot tương tác. Một hàng train bị xóa nếu có giá trị ngoài ngưỡng ở ít nhất một cột số. Lần chạy hiện tại phát hiện 571 điểm outlier theo từng cột; một hàng có thể bị tính nhiều lần. Tổng cộng 491 hàng train bị xóa, còn 2.269 hàng train. Test không bị lọc.

## 4. X, y, null và encoding

`price_vnd` là biến đích `y`. `group_id` chỉ dùng để chia tập; không được xuất trong X hoặc y. X gồm các đặc trưng còn lại trong danh sách đã chọn.

- Điền median cho `engine_l`, `km` và `seats`. `doors` không có trong danh sách cột đã chọn nên không được xử lý.
- Điền `unknown` cho `color`, `origin`, `body_type` và `drivetrain`.
- Null ở các trường phân loại khác được giữ như một nhãn riêng `__missing__` để encoder có thể xử lý.
- One-Hot Encoding: `brand`, `fuel`, `transmission`, `origin`, `body_type`, `drivetrain`, `color`, `engine_category`, `km_category`, `is_imported`.
- Frequency Encoding: `model`, `city`. Mapping tần suất được tính từ train; giá trị chưa gặp trong test nhận 0.
- Không dùng `StandardScaler`.

Median imputer, One-Hot Encoder và frequency mapping chỉ fit trên train đã lọc; sau đó dùng chính các object đó để transform test. Các bộ đã fit được lưu để tái sử dụng.

## 5. File đầu ra

`cars_with_feature_selection.csv` được lưu trong `data/processed/`. Các tập dùng cho mô hình và artifacts nằm trong `data/processed/data_for_model/`:

| File | Nội dung | Kích thước sau lần chạy hiện tại |
|---|---|---:|
| `X_train.csv` | Đặc trưng train sau impute/encoding; không có `price_vnd` hay `group_id` | 2.269 × 90 |
| `X_test.csv` | Đặc trưng test sau transform bằng bộ fit trên train | 694 × 90 |
| `Y_train.csv` | `price_vnd` cho train | 2.269 × 1 |
| `Y_test.csv` | `price_vnd` cho test | 694 × 1 |
| `preprocessing_artifacts.joblib` | Imputer, One-Hot Encoder, frequency mapping, ngưỡng IQR và thứ tự cột | — |

Lệnh lưu không ghi index thành cột thừa. Sau xử lý, các CSV X/Y hiện không còn giá trị null.

## Chạy lại

Mở `data/data_processing/preprocessing.ipynb` bằng kernel dự án và chạy các ô theo thứ tự từ đầu đến cuối. Notebook tự tìm thư mục gốc repo dựa trên file `data/processed/cars_with_engineered_features.csv`.
