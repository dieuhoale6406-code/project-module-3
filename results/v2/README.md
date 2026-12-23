# Định giá ô tô cũ · Báo cáo v2 ngày 24/12/2026

**Kết luận tạm thời.** Trên cùng các tập validation, Random Forest giảm MAPE từ 17,65% xuống 16,08% khi tăng số tin dùng để học. Cả 5 fold đều cải thiện. Linear dùng log giá đạt RMSE thấp hơn Random Forest. Cần có Ridge và LightGBM trước khi xếp hạng ba ứng viên. Chưa tinh chỉnh, chấm test hay xuất mô hình triển khai.

## 1. Dữ liệu và cách chia

[Dữ liệu v2](../../data/v2/README.md) có 6.063 tin rao và 5.297 nhóm xe ước tính. So với 3.454 tin v1, v2 tăng 2.609 tin (75,5%). Oto.com.vn chưa truy cập được, tỷ trọng nguồn và cơ cấu mẫu đã thay đổi.

- `split_by_car` dành riêng 1.060 nhóm, tương ứng 1.207 tin, cho test. Có 4.856 tin thuộc 4.237 nhóm để phát triển mô hình.
- `GroupKFold` chia 5 lượt trên train. Mỗi lượt học từ 3.884 hoặc 3.885 tin và kiểm tra trên 972 hoặc 971 tin. Mỗi nhóm chỉ ở một phía trong từng lượt.
- [Rà soát rò rỉ](leakage_review.md) phát hiện 904 tin có mã theo nguồn hoặc URL từng xuất hiện ở v1, trong đó 167 tin nằm ở test v2. Để riêng cả nhóm có tin trùng sẽ còn 1.002 tin test trong 899 nhóm chưa khớp khóa cũ. Chưa thể khẳng định mọi xe ở phần này đều mới vì cùng xe có thể được đăng dưới mã khác.

## 2. Điểm trên 5 fold

Các dòng là trung bình không trọng số của 5 fold. MAPE kèm độ lệch chuẩn giữa các fold, đơn vị %. MAE và RMSE dưới đây tính bằng triệu đồng. [CSV so sánh](cv_results.csv) và [điểm từng fold](cv/folds/) lưu sai số tiền bằng VND.

| Phương pháp | MAPE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Dự đoán trung vị | 61,28 ± 4,18 | 434,04 | 941,83 | −0,073 |
| Linear cơ bản | 60,74 ± 3,37 | 356,73 | 697,83 | 0,410 |
| Linear mở rộng | 42,48 ± 2,65 | 219,48 | 503,55 | 0,691 |
| Linear mở rộng, log giá | 16,51 ± 1,77 | 137,97 | **374,82** | **0,825** |
| Random Forest, log giá | **16,08 ± 1,10** | **134,96** | 390,57 | 0,814 |

Linear cơ bản dùng tuổi, km và hãng. Hai dòng Linear mở rộng là thí nghiệm bổ sung để phân biệt tác động của bộ đầu vào và biến đổi log. Với cùng thông số mở rộng, học trực tiếp giá tạo 207 dự đoán âm trên validation, học log giá không tạo dự đoán âm. Không cắt dự đoán khi tính điểm.

[Random Forest](../../src/random_forest.py) dùng 100 cây, lấy mẫu có hoàn lại và cố định seed 42. Mỗi cây dự đoán `log1p(price_vnd)`. Lấy trung bình trên thang log rồi dùng `expm1` để trả giá bằng VND. Rừng có thể học tương tác giữa đời xe, dòng xe và số km nhưng khó ngoại suy ra ngoài giá đã gặp. So với Linear log giá, MAPE thấp hơn 0,43 điểm phần trăm, RMSE cao hơn khoảng 15,76 triệu đồng. Chưa có căn cứ kết luận một phương pháp tốt hơn cho mọi mức giá.

Bộ xử lý đang dùng là [car_inputs.py](../../src/car_inputs.py) cho thử nghiệm, chờ tích hợp pipeline của nhóm. Tuổi xe bằng năm đăng trừ năm sản xuất. Thiếu ngày đăng thì giữ tuổi thiếu, mỗi fold học trung vị trên phần học để điền. Các mô hình mở rộng có cờ thiếu tuổi, không dùng km/năm. Mỗi fold học lại toàn bộ thống kê, mã hóa và chuẩn hóa. Không dùng giá xe mới, mã tin, URL, nguồn hay mã nhóm làm đầu vào.

## 3. Đo tác động của số lượng tin

[Thí nghiệm quy mô mẫu](../../src/sample_size.py) lấy cả hai mức từ **cùng dữ liệu v2** để tránh lẫn ảnh hưởng của thay đổi nguồn, ngày đăng và tập kiểm tra. Giữ nguyên cấu hình, tập validation và cách tính điểm. Trong từng fold, chọn ngẫu nhiên nguyên nhóm từ phần học để đạt 2.208 tin, tương ứng số tin học mỗi fold của v1. Lặp với seed 42, 43, 44, lấy trung bình ba lần trong mỗi fold rồi trung bình 5 fold. Mức đầy đủ dùng tất cả tin học của fold. Seed mô hình giữ nguyên.

| Phương pháp | MAPE với 2.208 tin | MAPE với 3.884–3.885 tin | Mức thay đổi | Số fold giảm MAPE |
|---|---:|---:|---:|---:|
| Linear cơ bản | 60,17% | 60,74% | +0,58 điểm % | 1/5 |
| Linear mở rộng, log giá | 18,19% | 16,51% | −1,68 điểm % | 5/5 |
| Random Forest | 17,65% | 16,08% | −1,56 điểm % | 5/5 |

Chênh lệch tính trước khi làm tròn. Với Random Forest, MAE giảm từ 151,18 xuống 134,96 triệu đồng, RMSE giảm từ 429,17 xuống 390,57 triệu đồng. Kết quả ủng hộ việc tăng số mẫu cho hai mô hình mở rộng trong phạm vi v2. Chưa thể suy ra cùng mức cải thiện khi triển khai ở nguồn khác hoặc thời điểm khác.

Xem [tổng hợp](sample_size.csv) và [60 dòng kết quả từng lượt](sample_size_folds.csv). Các mã `split_id` cho phép kiểm tra tập validation khớp với kết quả CV ở mục 2.

## 4. Chạy lại từ gốc dự án trên nhánh local/ml-v2

Dùng môi trường đã cài `requirements.txt`. Lần chạy này dùng Python 3.14.3, pandas 3.1.1, NumPy 2.5.5 và scikit-learn 1.9.1.

```powershell
python -m src.leakage_review
python -m src.compare_models
python -m src.sample_size
python -m pytest -q
```

Có thể chạy riêng `python -m src.random_forest`. [Notebook 04](../../notebooks/04_Modeling.ipynb) đọc và đối chiếu điểm đã lưu. Nếu dữ liệu hoặc bộ xử lý đổi, chạy lại toàn bộ phương pháp trước khi so sánh.

## 5. Bàn giao cho nhóm

- **Xuân Vũ** đọc CSV v2, giữ `listing_id` dạng chuỗi, gọi `split_by_car` trước các phân tích phục vụ mô hình. Rà thiếu ngày đăng theo nguồn, không thay bằng ngày crawl. Chạy lại EDA, chọn đặc trưng, hoàn thiện pipeline nhận xe thô và Ridge. Chỉ fit các bước học thống kê trên phần học từng fold.
- **Trường Vũ** tích hợp LightGBM với cùng phần train và 5 fold. Đối chiếu trường nhập trên giao diện với API và kiểu dữ liệu của pipeline. Không yêu cầu người nhập cung cấp ngày đăng lịch sử khi định giá hiện tại.
- **Diệu Hòa** bàn giao hàm [evaluate](../../src/evaluate.py) trước khi hai mô hình xuất điểm. Cả hai dùng `dataset_id=training_id(train)`, truyền hai cột ngày riêng khi tính tuổi trong pipeline, đặt tên `ridge` hoặc `lightgbm`. Chạy lại các mô hình với pipeline đã chốt. Khóa cấu hình và phương án đối chiếu v1 trước khi chấm test.
