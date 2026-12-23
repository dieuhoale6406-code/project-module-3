# Đánh giá mô hình trên dữ liệu v1

Bản ngày 23/12/2026 phục vụ rà rò rỉ dữ liệu và viết phần thực nghiệm trước tinh chỉnh. Kết quả dưới đây dự đoán **giá rao bán**. Chưa có điểm kiểm thử cuối của ứng viên được chọn.

## 1. Rà rò rỉ dữ liệu

Nếu cùng một xe xuất hiện ở hai trang, việc chia ngẫu nhiên từng tin có thể cho mô hình học giá của xe trước khi dự đoán chính chiếc xe đó. Một rủi ro khác là dùng dữ liệu của phần chấm để chọn biến, điền thiếu hoặc học cách mã hóa.

| Kiểm tra | Kết quả trên v1 |
|---|---|
| Khóa tin và URL | 3.454 tin, không lặp cặp nguồn và mã tin. Không trùng URL giữa train và test hay giữa hai phần của mỗi fold. |
| [Chia theo nhóm](../src/splitting.py) | GroupShuffleSplit với seed 42 giữ riêng 633 nhóm gồm 694 tin. Train có 2.532 nhóm gồm 2.760 tin. Không có mã nhóm chung giữa hai tập. |
| [Đánh giá chéo](../src/evaluate.py) | GroupKFold chia riêng train. Mỗi lần học từ 2.208 tin và chấm 552 tin. Số nhóm được chấm lần lượt là 506, 506, 506, 507, 507. Mỗi tin được chấm đúng một lần, không trùng nhóm với phần học. |
| Đầu vào | [Hai baseline](../src/baseline.py) và [Random Forest](../src/random_forest.py) không nhận giá, mã tin, URL, tiêu đề hay mã nhóm. Thời điểm thu thập chỉ dùng để tính tuổi. |
| Học trong fold | Mỗi lần tạo bản sao mới của pipeline. Trung vị, chuẩn hóa và bộ mã hóa được học lại trên phần huấn luyện của fold. Kiểm thử thay giá ở phần test của dữ liệu giả lập cho cùng điểm CV. |

**Giới hạn của việc nhận diện xe.** [Quy tắc ghép](../data/merge_sources.py) dùng hãng, dòng, đời, chênh lệch km tối đa 1.000 và chênh lệch giá tối đa 5% của giá cao hơn khi nối hai tin. Giá có ảnh hưởng đến việc tạo nhóm trước khi chia. Mã nhóm chỉ phục vụ chia tập. Nối bắc cầu có thể gộp nhầm, còn xe thay đổi giá nhiều hoặc thiếu km có thể bị bỏ sót. Không có mã định danh xe tuyệt đối để chứng minh mọi xe đều khác nhau.

[Rà nhóm trên train](../data/audit_groups.py) đánh dấu 281 nhóm cần kiểm tra, gồm 47 nhóm có thông số mâu thuẫn, 4 nhóm có khoảng cách vượt ngưỡng ghép trực tiếp và 231 nhóm đơn thiếu km. Các loại cờ có thể trùng nhau. Giữ nguyên v1 để tái lập kết quả. Nếu sửa quy tắc nhóm, tạo phiên bản mới và chấm lại toàn bộ phương pháp.

**Giới hạn của test v1.** Trong [bản xử lý dữ liệu đã rà](https://github.com/dieuhoale6406-code/project-module-3/blob/ceaa739ebc38f153cd911314ad012b2628419554/data/data_processing/feature_selection.ipynb), mô hình thăm dò học trên `X_train, y_train`, sau đó gọi `predict(X_test)` và tính MAE, RMSE, R² với `y_test`. Điều này chứng minh đã xem điểm trên 694 tin, chưa đủ để nói mô hình học trực tiếp từ test hoặc biến được chọn theo điểm test. Giữ nguyên test trong quá trình so sánh và tuning. Khi báo cáo điểm cuối v1 cần nêu lần chấm thăm dò. Muốn có đánh giá độc lập, thu thêm một lô tin sau khi khóa cấu hình và kiểm tra trùng xe với dữ liệu đã dùng.

**Khi tích hợp các nhánh.** Chỉ dùng train để EDA phục vụ quyết định mô hình. [Notebook xử lý trước](https://github.com/dieuhoale6406-code/project-module-3/blob/ceaa739ebc38f153cd911314ad012b2628419554/data/data_processing/preprocessing.ipynb) học trung vị và one-hot trên train trước khi xuất CSV. Nếu chia CV từ các CSV đó, thống kê của fold chấm đã tham gia bước xử lý. Đưa các bước học từ dữ liệu, kể cả chọn biến bằng giá hoặc học tần suất, vào từng fold. Không lọc tập chấm theo giá. Chạy lại các ứng viên khi đổi bộ xử lý chung. Rà riêng mã Ridge và LightGBM trước khi chọn.

## 2. Thực nghiệm trước tinh chỉnh

[Bảng điểm](../results/cv_results.csv) lấy trung bình đều trên năm fold. Độ lệch chuẩn MAPE mô tả dao động giữa các fold. MAPE là trung bình sai số tuyệt đối chia cho giá rao thật. MAE cho biết quy mô sai số bằng tiền, RMSE nhấn mạnh sai số lớn. R² đo mức cải thiện so với dự đoán bằng trung bình giá của phần chấm.

| Phương pháp | MAPE trung bình ± độ lệch chuẩn (%) | MAE (triệu đồng) | RMSE (triệu đồng) | R² |
|---|---:|---:|---:|---:|
| Trung vị | 63,42 ± 2,34 | 494,29 | 1.035,19 | −0,088 |
| Tuyến tính với tuổi, km, hãng | 56,76 ± 3,96 | 372,66 | 696,73 | 0,505 |
| Random Forest, 100 cây, seed 42, log giá | 17,93 ± 0,56 | 168,89 | 439,27 | 0,804 |

Random Forest giảm MAPE 38,83 điểm phần trăm so với baseline tuyến tính. Hai cấu hình cũng khác đầu vào và biến đổi giá. Trong [thí nghiệm tuyến tính mở rộng](../results/linear_experiment.csv), khi dùng cùng thông số và log giá, hồi quy tuyến tính đạt MAPE 17,22% và RMSE 516,27 triệu đồng. Rừng có MAPE cao hơn khoảng 0,71 điểm phần trăm nhưng RMSE thấp hơn khoảng 77 triệu đồng. Thí nghiệm này cung cấp thêm mốc đối chiếu, nằm ngoài ba ứng viên theo kế hoạch. Cần kiểm tra thêm sai số theo phân khúc giá.

## 3. Điều kiện chốt kết quả

- Chờ Ridge và LightGBM trước tuning. [Bảng so sánh](../notebooks/04_Modeling.ipynb) kiểm tra mã nhận diện từng fold từ chỉ số dòng, nhóm và nhãn, sau đó kiểm tra điểm tổng hợp. Bước này không tự xác minh mã nguồn tạo đặc trưng hay nội dung các cột đầu vào.
- Đối chiếu phiên bản dữ liệu, tiền xử lý và mục tiêu giữa ba ứng viên. Ưu tiên MAPE thấp nhất, ghi thêm MAE, RMSE và độ lệch giữa các fold. Nếu mô hình đơn giản hơn đạt kết quả tốt hơn thì nêu rõ trong báo cáo.
- Sau khi tinh chỉnh trên train, bổ sung kết quả trước và sau tuning, cấu hình, dự đoán và sai số trên test. CV đã dùng để lựa chọn nên không đại diện cho đánh giá độc lập.
- Giới hạn khi triển khai gồm giá rao có thể khác giá giao dịch, tuổi ước lượng theo năm thu thập, dữ liệu thiếu km, khả năng trùng xe và biến động giá theo thời gian. MAPE trung bình không đảm bảo sai số tối đa cho từng xe.
