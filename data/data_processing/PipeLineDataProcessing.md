# Pipeline tiền xử lý dữ liệu v2

Nguồn mới: `data/v2/processed/cars_merged.csv`. Các notebook trong `data/data_processing` dùng chung mã trong `src/`; dữ liệu đã fit được lưu dưới `data/v2/processed/`.

## Thành phần dùng chung

- [`src/features.py`](../../src/features.py): tạo `car_age`, `km_per_year`, `km_category`, `engine_category`; dưới 1,5L gộp, xe điện tách riêng, không tạo `is_imported`.
- [`src/preprocessing.py`](../../src/preprocessing.py): pipeline model/backend nhận dữ liệu xe thô. [`src/build_processor.py`](../../src/build_processor.py): `build_processor`, xử lý X/Y CSV và scaler tùy chọn; notebook EDA feature importance tắt scaler, notebook preprocessing bật scaler.
- [`src/data_quality.py`](../../src/data_quality.py): kiểm tra mâu thuẫn theo miền, trả audit theo hàng/cột/giá trị/lý do. IQR không được dùng như luật xóa tự động.
- [`src/splitting.py`](../../src/splitting.py): chia theo `group_id` để cùng một xe không lọt vào cả train và test.

## Thứ tự chạy notebook

1. `feature_engineering.ipynb`: đọc CSV v2, tạo biến và ghi `cars_with_engineered_features.csv`.
2. `eda_data.ipynb`: thống kê missingness theo source, giá, NMI (đã bỏ ID/cột hằng) và Spearman.
3. `preprocessing.ipynb`: audit lỗi hard-rule, boxplot và bảng outlier trên train; giữ các IQR extreme hợp lý; xử lý thiếu, mã hóa, StandardScaler và xuất bộ scaled vào `data_for_model/`.
4. `preprocessing_for_feature_importance.ipynb`: tự chuẩn bị bộ riêng không scale, từ chọn cột đến imputation/encoding và xuất artifacts.
5. `feature_selection.ipynb`: fit Random Forest trên train, gom importance từ cột mã hóa về thuộc tính gốc, đo MAE/RMSE/R² trên test.

## Chuẩn bị train/test

Tập cột dự báo giữ `brand, year, fuel, body_type, model, engine_l, km, seats, transmission, drivetrain, engine_category, origin, color, km_category, city, car_age, km_per_year`. `price_vnd` là target; `group_id` chỉ dùng chia nhóm và không xuất trong X/Y. Không đưa ID, URL, title, new price hoặc `is_imported` vào mô hình.

`engine_l`, `km`, `seats`, `car_age`, `km_per_year` điền median học từ train; `doors` cũng được median-impute như cột phụ trợ nhưng không đưa vào X. `color`, `origin`, `body_type`, `drivetrain` điền `unknown`; category thiếu khác được giữ qua `__missing__`. One-hot: brand, fuel, transmission, origin, body_type, drivetrain, color, engine_category, km_category. Frequency encoding: model và city.

`preprocessing.ipynb` median-impute trước, áp dụng `log1p` cho `km_per_year`, `km`, `car_age`, sau đó scale các giá trị numeric và frequency-encoded bằng StandardScaler fit trên train; one-hot không scale. Boxplot sau log được hiển thị. `price_vnd` trong Y vẫn là VND gốc. RandomForestRegressor được bọc bởi `TransformedTargetRegressor(func=log1p, inverse_func=expm1)`, nên `predict()` tự trả VND. Thử nghiệm holdout đạt MAE 146,4 triệu, RMSE 473,3 triệu, R² 0,749. Notebook lưu `data_for_model/X_train.csv`, `X_test.csv`, `Y_train.csv`, `Y_test.csv`, artifacts, model `preprocessing_price_ttr_model.joblib` và `preprocessing_price_ttr_metrics.json`. `preprocessing_for_feature_importance.ipynb` chạy pipeline riêng tương tự nhưng không log các cột và StandardScaler tắt, lưu bộ riêng `data_for_feature_importance/X_train_feature_importance.csv`, `X_test_feature_importance.csv`, `y_train_feature_importance.csv`, `y_test_feature_importance.csv` và `feature_importance_preprocessing_artifacts.joblib`. `feature_selection.ipynb` đọc bộ không scale để đánh giá Random Forest.

`GroupShuffleSplit(test_size=0.2, random_state=42)` tạo train 4.862 hàng và test 1.200 hàng sau khi loại một hàng doors=0. Các CSV X/Y nằm ở `data/v2/processed/data_for_model/`; `preprocessing_artifacts.joblib` lưu imputer, encoder, frequency mapping và thông tin cột.


## Cơ sở chọn feature

Giữ 17 đầu vào: `brand, year, fuel, body_type, model, engine_l, km, seats, transmission, drivetrain, engine_category, origin, color, km_category, city, car_age, km_per_year`. `year`, `engine_l`, `km`, `seats` có liên hệ mô tả với giá lần lượt Spearman +0,368, +0,546, −0,291, +0,163. `car_age` và `km_per_year` được thêm để thử thông tin tuổi/usage tại thời điểm rao bán; km/năm có liên hệ đơn biến rất yếu nên giữ như feature thử nghiệm, không mặc định hữu ích. Hãng/model, thông số động cơ, nhiên liệu, truyền động, thân xe và màu mô tả phân khúc; origin/city mô tả nguồn gốc và thị trường. Category one-hot giúp thử khác biệt theo nhóm, model/city dùng frequency để khống chế độ rộng do nhiều giá trị.

`is_imported` bị bỏ vì trùng ý nghĩa với `origin`; ID/URL/group không làm X; `group_id` chỉ chia nhóm. Cột new price bỏ do toàn null/`none`; `doors` chỉ median-impute phụ trợ, không đưa X; `interior_color` bỏ do thiếu nhiều. Các lý do và bằng chứng EDA chi tiết nằm trong mục “Vì sao chọn các feature này” của [Insight.md](Insight.md).

## Outlier và lỗi chắc chắn

IQR fences được tính chỉ trên train và boxplot hiển thị đầy đủ các cột số. Bảng điểm ngoại lai đi kèm brand, year, fuel, body type, model, engine, km, seats, transmission, drivetrain, engine category, origin, color, km category, city, price và `is_imported` chỉ để xem (không được đưa vào X). IQR chỉ đánh dấu để kiểm tra. Hàng bị xóa phải vi phạm quy tắc rõ như giá ngoài miền, km âm/quá giới hạn, năm xe sau ngày đăng tin, engine/seats/doors phi thực tế. Danh sách lưu `invalid_values_removed.csv`; dữ liệu hiện tại chỉ có doors=0 ở một Toyota Hiace.

## Pipeline dùng cho model/backend

`src.preprocessing.build_model_pipeline(estimator, use_standard_scaler=False)` nhận trực tiếp DataFrame xe thô. Nó tự tạo feature, fit imputer/mã hóa trong pipeline rồi fit estimator; vì vậy backend và model training dùng cùng một biến đổi, và CV có thể clone pipeline để fit riêng từng fold. Chạy `python -m src.train` để huấn luyện Random Forest triển khai, lưu `backend/model/best_model.joblib` cùng `results/test_metrics.json`.
