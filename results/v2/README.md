# Định giá ô tô cũ · Báo cáo v2 ngày 25/12/2026

**Kết luận tạm thời.** Trên cùng 5 fold validation và cùng 10 cột đầu vào của `car_features`, LightGBM cấu hình mặc định (dùng cột `category` bản địa) đạt MAPE 14,81% (thắng 5/5 fold so với cả Random Forest 15,98% và Linear mở rộng log giá 16,51%), MAE 128,09 triệu đồng, còn RMSE gần ngang nhau (379,70 so với 376,44 và 382,79 triệu đồng). Cần có thêm Ridge và chốt bộ xử lý chung trước khi xếp hạng chính thức ba ứng viên. Chưa tinh chỉnh, chấm test hay xuất mô hình triển khai.

## 1. Dữ liệu và cách chia

[Dữ liệu v2](../../data/v2/README.md) có 6.063 tin rao và 5.297 nhóm xe ước tính. So với 3.454 tin v1, v2 tăng 2.609 tin (75,5%). Oto.com.vn chưa truy cập được, tỷ trọng nguồn và cơ cấu mẫu đã thay đổi.

- `split_by_car` dành riêng 1.060 nhóm, tương ứng 1.207 tin, cho test. Có 4.856 tin thuộc 4.237 nhóm để phát triển mô hình.
- `GroupKFold` chia 5 lượt trên train. Mỗi lượt học từ 3.884 hoặc 3.885 tin và kiểm tra trên 972 hoặc 971 tin. Mỗi nhóm chỉ ở một phía trong từng lượt.
- [Rà soát rò rỉ](leakage_review.md) phát hiện 904 tin có mã theo nguồn hoặc URL từng xuất hiện ở v1, trong đó 167 tin nằm ở test v2. Để riêng cả nhóm có tin trùng sẽ còn 1.002 tin test trong 899 nhóm chưa khớp khóa cũ. Chưa thể khẳng định mọi xe ở phần này đều mới vì cùng xe có thể được đăng dưới mã khác.

## 2. Điểm trên 5 fold

Các dòng là trung bình không trọng số của 5 fold. MAPE kèm độ lệch chuẩn giữa các fold, đơn vị %. MAE và RMSE dưới đây tính bằng triệu đồng. [CSV so sánh](cv_results.csv) và [điểm từng fold](cv/folds/) lưu sai số tiền bằng VND.

| Phương pháp | MAPE | MAE | RMSE | R² |
|---|---:|---:|---:|---:|
| Baseline 1: Dự đoán trung vị | 61,28 ± 4,18 | 434,04 | 941,83 | −0,073 |
| Baseline 2: Linear cơ bản, log giá | 35,90 ± 1,52 | 291,53 | 635,79 | 0,509 |
| Mốc cần vượt: Linear mở rộng, log giá | 16,51 ± 1,60 | 137,78 | **376,44** | **0,824** |
| Random Forest, log giá | 15,98 ± 0,97 | 132,11 | 382,79 | 0,821 |
| LightGBM mặc định, log giá | **14,81 ± 1,08** | **128,09** | 379,70 | 0,822 |

Linear cơ bản dùng tuổi, km và hãng. Linear mở rộng dùng thêm dòng xe và thông số. Ridge, Random Forest và LightGBM cần so với mốc 16,51%, không chỉ với hai baseline. Không cắt dự đoán khi tính điểm.

**Vì sao học log giá.** Xe mất giá theo phần trăm, còn mô hình học trực tiếp giá trừ một số tiền cố định mỗi năm. Hai thử nghiệm học giá gốc chỉ dùng để đối chiếu. Linear cơ bản đạt MAPE 59,95% và đoán giá âm cho 162 trong 4.856 tin validation. Linear mở rộng đạt 42,04% và đoán âm 201 tin. Hai bản log giá không có dự đoán âm.

[Random Forest](../../src/random_forest.py) dùng 100 cây, lấy mẫu có hoàn lại và cố định seed 42. Mỗi cây dự đoán `log1p(price_vnd)`. Lấy trung bình trên thang log rồi dùng `expm1` để trả giá bằng VND. Rừng có thể học tương tác giữa đời xe, dòng xe và số km nhưng khó ngoại suy ra ngoài giá đã gặp. So với Linear log giá, MAPE thấp hơn 0,53 điểm phần trăm nhưng chỉ thắng 3/5 fold, RMSE cao hơn khoảng 6,34 triệu đồng. Chưa có căn cứ kết luận một phương pháp tốt hơn cho mọi mức giá.

[LightGBM](../../src/lightgbm.py) dùng cấu hình mặc định trước tuning (100 cây boosting tuần tự, `learning_rate=0.1`, `num_leaves=31`, `min_child_samples=20`, seed 42) trên `log1p(price_vnd)` và đổi ngược bằng `expm1`. Thay vì bung one-hot (khiến ngưỡng mặc định `min_child_samples=20` bỏ qua 237/300 dòng xe ít gặp, cho MAPE 17,69%), pipeline `LightGBMCarPreprocessor` dùng cùng `car_features` nhưng giữ 6 cột phân loại ở dạng `category` bản địa của LightGBM (danh sách nhãn chỉ fit trên phần học từng fold, nhãn lạ chuyển thành thiếu) và giữ nguyên `NaN` ở cột số để cây tự học hướng rẽ. Kết quả đạt MAPE 14,81% (giảm 1,70 điểm % so với Linear mở rộng và 1,17 điểm % so với Random Forest, thắng 5/5 fold), MAE 128,09 triệu đồng, RMSE 379,70 triệu đồng. Siêu tham số sẽ chỉ xem xét ở bước tinh chỉnh trên train sau khi đủ ba ứng viên.

Bộ xử lý đang dùng là [car_inputs.py](../../src/car_inputs.py) cho thử nghiệm, chờ tích hợp pipeline của nhóm. Tuổi xe bằng năm đăng trừ năm sản xuất, thiếu ngày đăng thì dùng năm crawl. Không đưa cờ thiếu ngày đăng vào mô hình. Không dùng km/năm. Mỗi fold học lại toàn bộ thống kê, mã hóa và chuẩn hóa. Không dùng giá xe mới, mã tin, URL, nguồn hay mã nhóm làm đầu vào.

### Vì sao tính tuổi theo năm đăng

Bản ngày 24/12 để trống tuổi của 682 tin train thiếu ngày đăng (14%, đều từ Carpla) rồi điền trung vị, dù đã biết năm sản xuất. Bản này dùng năm crawl cho các tin đó và bỏ cờ thiếu tuổi.

Giữ năm đăng cho các tin còn lại vì giá có dấu hiệu gắn với lúc đăng. Đây là phân tích riêng trên train, mã chưa lưu trong dự án:

- 346 tin Carpla có ngày đăng xuất hiện ở cả v1 và v2, cách nhau khoảng 2 tuần. Không tin nào đổi giá.
- So xe Carpla cùng dòng, cùng đời và chỉnh theo số km, tin đăng sớm hơn 1 năm có giá cao hơn khoảng 5,8% (khoảng tin cậy 95%: 2,6–9,0%). Mức chênh giữa hai đời xe liền nhau khoảng 7%.

Bằng chứng chưa chắc chắn. Tin tồn tại lâu có thể vốn được rao cao, và chỉ có 2 tuần để đối chiếu giá. So với dùng năm crawl cho mọi tin, Linear mở rộng giảm MAPE từ 16,71% xuống 16,51% ở cả 5 fold, còn Random Forest gần như không đổi.

**Hạn chế.** Với 682 tin thiếu ngày, năm crawl có thể lớn hơn năm đăng nên xe bị tính già hơn. Hai mô hình đoán các tin này thấp hơn giá rao khoảng 7–11% (trung vị). Cần xem lại khi phân tích sai số theo nguồn.

## 3. Đo tác động của số lượng tin

[Thí nghiệm quy mô mẫu](../../src/sample_size.py) lấy cả hai mức từ **cùng dữ liệu v2** để tránh lẫn ảnh hưởng của thay đổi nguồn, ngày đăng và tập kiểm tra. Giữ nguyên cấu hình, tập validation và cách tính điểm. Trong từng fold, chọn ngẫu nhiên nguyên nhóm từ phần học để đạt 2.208 tin, tương ứng số tin học mỗi fold của v1. Lặp với seed 42, 43, 44, lấy trung bình ba lần trong mỗi fold rồi trung bình 5 fold. Mức đầy đủ dùng tất cả tin học của fold. Seed mô hình giữ nguyên.

| Phương pháp | MAPE với 2.208 tin | MAPE với 3.884–3.885 tin | Mức thay đổi | Số fold giảm MAPE |
|---|---:|---:|---:|---:|
| Linear cơ bản, log giá | 35,97% | 35,90% | −0,07 điểm % | 3/5 |
| Linear mở rộng, log giá | 18,24% | 16,51% | −1,73 điểm % | 5/5 |
| Random Forest | 17,63% | 15,98% | −1,65 điểm % | 5/5 |

Chênh lệch tính trước khi làm tròn. Với Random Forest, MAE giảm từ 148,22 xuống 132,11 triệu đồng, RMSE giảm từ 420,04 xuống 382,79 triệu đồng. Kết quả ủng hộ việc tăng số mẫu cho hai mô hình mở rộng trong phạm vi v2. Chưa thể suy ra cùng mức cải thiện khi triển khai ở nguồn khác hoặc thời điểm khác.

Xem [tổng hợp](sample_size.csv) và [60 dòng kết quả từng lượt](sample_size_folds.csv). Các mã `split_id` cho phép kiểm tra tập validation khớp với kết quả CV ở mục 2.

## 4. Chạy lại từ gốc dự án

Dùng môi trường đã cài `requirements.txt`. Lần chạy này dùng Python 3.14.3, pandas 3.1.1, NumPy 2.5.5 và scikit-learn 1.9.1.

```powershell
python -m src.leakage_review
python -m src.compare_models
python -m src.sample_size
python -m pytest -q
```

Có thể chạy riêng `python -m src.random_forest` hoặc `python -m src.lightgbm`. [Notebook 04](../../notebooks/04_Modeling.ipynb) đọc và đối chiếu điểm đã lưu. Nếu dữ liệu hoặc bộ xử lý đổi, chạy lại toàn bộ phương pháp trước khi so sánh.

## 5. Bàn giao cho nhóm

- **Xuân Vũ** đọc CSV v2, giữ `listing_id` dạng chuỗi, gọi `split_by_car` trước các phân tích phục vụ mô hình. Tính `car_age` bằng năm đăng trừ `year`, thiếu ngày thì dùng năm crawl. Có thể gọi `listing_age` trong `src/car_inputs.py`. Chạy lại EDA, chọn đặc trưng, hoàn thiện pipeline nhận xe thô và Ridge. Chỉ fit các bước học thống kê trên phần học từng fold.
- **Trường Vũ** tích hợp LightGBM với cùng phần train và 5 fold. Đối chiếu trường nhập trên giao diện với API và kiểu dữ liệu của pipeline. Không yêu cầu người nhập cung cấp ngày đăng lịch sử khi định giá hiện tại.
- **Diệu Hòa** bàn giao hàm [evaluate](../../src/evaluate.py) trước khi hai mô hình xuất điểm. Cả hai dùng `dataset_id=training_id(train)`, truyền riêng `crawled_at` và `posted_at` khi tính tuổi trong pipeline, đặt tên `ridge` hoặc `lightgbm`. Chạy lại các mô hình với pipeline đã chốt. Khóa cấu hình và phương án đối chiếu v1 trước khi chấm test.
