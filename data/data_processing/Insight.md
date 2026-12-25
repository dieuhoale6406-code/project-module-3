# EDA insights — dữ liệu xe v2

## Phạm vi và chất lượng dữ liệu

Nguồn hiện tại là `data/v2/processed/cars_merged.csv`, gồm **6.063 tin × 25 cột**, thu thập từ muaban (2.048), bonbanh (2.016) và carpla (1.999). Có 5.297 `group_id` khác nhau. Không có hàng trùng toàn bộ hoặc trùng khóa `(source, listing_id)`. Dữ liệu gốc có **27.076 ô thiếu / 151.575 ô (17,87%)**. `new_price_vnd` thiếu ở cả 6.063 hàng và `new_price_level` chỉ có `none`, vì vậy hai cột này không dùng để biểu diễn hay làm đầu vào mô hình.

| Thuộc tính | Thiếu | Tỷ lệ trên 6.063 |
|---|---:|---:|
| interior_color | 4.066 | 67,06% |
| drivetrain | 4.047 | 66,75% |
| doors | 4.047 | 66,75% |
| engine_l | 3.820 | 63,01% |
| color | 2.063 | 34,02% |
| posted_at | 841 | 13,87% |
| origin | 818 | 13,49% |
| body_type | 570 | 9,40% |
| km | 380 | 6,27% |
| seats | 265 | 4,37% |

Missingness khác nhau mạnh theo nguồn: `engine_l` thiếu 100% ở muaban, khoảng 83,8% ở carpla nhưng khoảng 4,8% ở bonbanh; `drivetrain` thiếu toàn bộ ở muaban và carpla nhưng không thiếu ở bonbanh. Điều này có thể khiến mô hình nhận diện dấu vết nguồn crawl cùng với thông tin xe. Notebook vẽ heatmap tỷ lệ thiếu từng thuộc tính theo nguồn để rà soát khác biệt này. Với biến số, pipeline điền median học từ train; biến phân loại dùng nhãn `unknown`/`__missing__` để giữ hàng và thể hiện rõ tình trạng thiếu.

## Cơ cấu hãng và dòng xe

Toyota có 1.112 tin (18,34%), Ford 988 (16,30%), Mitsubishi 605 (9,98%), Mercedes-Benz 559 (9,22%). Có 47 hãng và 325 model. Tỷ lệ tin tập trung ở một số hãng cho thấy điểm số tổng thể có thể phản ánh tốt các hãng phổ biến hơn; sai số theo nhóm hãng ít mẫu cần được rà riêng. `brand` được one-hot, còn `model` dùng frequency encoding để tránh tạo hàng trăm cột thưa.

## Giá rao bán và các liên hệ đơn biến

Giá có **6.063 mẫu**, trung vị **569 triệu VND**, trung bình **818,9 triệu**, Q1 **398 triệu**, Q3 **850 triệu**, min **50 triệu** và max **16,789 tỷ**. Trung bình cao hơn trung vị và giá tối đa cách xa Q3, nên phân phối lệch phải. Các dải giá có lần lượt: dưới 200 triệu 350 xe; 200–500 triệu 2.159; 500 triệu–1 tỷ 2.430; 1–2 tỷ 720; trên 2 tỷ 404. Vì vậy median và RMSE/MAE cần được báo cùng nhau; thử biến đổi log mục tiêu có thể hữu ích nhưng phải kiểm chứng bằng holdout/CV.

Spearman với giá: dung tích máy **+0,546**, năm sản xuất **+0,368**, số km **−0,291**, số chỗ **+0,163**. Đây là quan hệ đơn biến, không phải tác động nhân quả; engine_l thiếu 63% nên liên hệ dung tích chỉ dựa trên phần quan sát được. Giá trung vị xe nhập khẩu là 655 triệu (n=2.790), so với 526 triệu xe trong nước (n=2.455); chênh lệch mô tả có thể đồng thời phản ánh hãng, đời và phân khúc xe, không nên diễn giải là hiệu ứng riêng của xuất xứ.

## Feature engineering và quyết định xử lý ngoại lai

`car_age` = năm đăng tin trừ năm sản xuất; khi thiếu `posted_at`, dùng `crawled_at`. `km_per_year` = km chia tuổi xe (mẫu tuổi 0 dùng mẫu số 1 để tránh chia 0). Đây là biến thử nghiệm, không hàm ý số km đi hàng năm chính xác. Các phân khúc km được giữ để thử nghiệm. Động cơ dưới 1,5L gộp thành `under 1.5l` vì dữ liệu gốc chỉ có 2 xe dưới 1L; xe điện có nhóm `electric` riêng và không gán dung tích động cơ đốt trong. `is_imported` không còn là feature.


## Vì sao chọn các feature này

Danh sách X dùng để thử dự đoán gồm `brand`, `year`, `fuel`, `body_type`, `model`, `engine_l`, `km`, `seats`, `transmission`, `drivetrain`, `engine_category`, `origin`, `color`, `km_category`, `city`, `car_age`, `km_per_year`. `price_vnd` là y; `group_id` chỉ để chia nhóm. Mục tiêu là kết hợp thông số xe, phân khúc, địa điểm và biến tuổi/usage, rồi đánh giá bằng holdout; đây là lựa chọn thử nghiệm chứ không khẳng định mọi cột đều có ích.

| Nhóm feature | Lý do giữ | Cách dùng / lưu ý |
|---|---|---|
| `year`, `car_age` | Năm sản xuất có Spearman **+0,368** với giá; tuổi xe diễn đạt trực tiếp độ cũ tại thời điểm rao bán. | Giữ cả hai để thử xem tuổi tại thời điểm đăng có bổ sung gì ngoài năm xe; chúng có liên hệ chặt nên kiểm tra importance và sai số, tránh diễn giải hai hiệu ứng độc lập. |
| `km`, `km_category`, `km_per_year` | `km` có Spearman **−0,291** với giá. Phân khúc km cho phép thử quan hệ phi tuyến; km/năm chuẩn hóa usage theo tuổi xe. | `km_per_year` là feature thử nghiệm, Spearman thô với giá gần **0**, nên có thể không giúp mô hình. Log1p chỉ áp dụng cho `km`, `car_age`, `km_per_year` trong bộ preprocessing đã scale, không áp dụng ở bộ feature importance. |
| `engine_l`, `engine_category` | `engine_l` có Spearman **+0,546**, lớn nhất trong các biến số đã rà; dung tích cũng có thể tạo ranh giới phân khúc phi tuyến. | `engine_l` thiếu **63,01%**, nên median imputation có thể làm giảm độ tin cậy; giữ category và missing indicator/encoding để so sánh. Dưới 1,5L gộp vì dưới 1L chỉ có 2 xe; xe điện tách nhóm. |
| `brand`, `model` | Hãng/model là nhận diện phân khúc và cấu hình xe. Dataset có **47 hãng, 325 model**; Toyota có 1.112 tin. | One-hot `brand`; frequency encode `model` để không tạo hàng trăm cột thưa và giảm rủi ro học quá sát model hiếm. |
| `fuel`, `transmission`, `body_type`, `drivetrain`, `seats` | Thể hiện hệ truyền động, kiểu thân xe, cấu hình và nhóm sử dụng; số chỗ có Spearman **+0,163**. | One-hot category; median cho `seats`. `drivetrain` thiếu nhiều và khác mạnh theo nguồn nên importance cần được đọc thận trọng. |
| `origin`, `color`, `city` | Xuất xứ và màu mô tả xe; thành phố có thể phản ánh thị trường/địa phương của tin đăng. Giá trung vị nhập khẩu **655 triệu** (n=2.790), trong nước **526 triệu** (n=2.455). | One-hot origin/color, frequency encode city. Chênh giá theo origin chỉ là mô tả, có thể lẫn với hãng và phân khúc. |

Các cột bị loại cũng có lý do: `is_imported` trùng ý nghĩa với `origin`; `listing_id`, URL và `group_id` là định danh/khóa chia nhóm, có thể gây leakage; `title` chứa nội dung pha trộn và khó áp dụng ổn định cho API; `new_price_vnd` thiếu ở toàn bộ 6.063 dòng và `new_price_level` chỉ là `none`; `interior_color` thiếu **67,06%**. `doors` được median-impute như cột phụ trợ theo yêu cầu nhưng không đưa vào X vì không có trong danh sách feature giữ lại. `source` không đưa vào X để mô hình không dựa vào dấu vết crawler; missingness theo nguồn vẫn được kiểm tra riêng trong EDA.

Việc chọn cuối cùng cần dựa vào cross-validation/holdout và sai số theo nhóm. Một Spearman thấp không chứng minh feature vô ích trong mô hình nhiều biến, và importance cao không chứng minh quan hệ nhân quả.

IQR dùng để đánh dấu điểm cần xem trên train, không phải lý do tự động xóa: xe sang giá cao, xe đời cũ hoặc xe chạy nhiều có thể hợp lệ. Bảng boxplot/outlier hiển thị giá trị cùng thông tin xe. Chỉ giá trị mâu thuẫn quy tắc miền mới bị loại. Trên CSV mới, duy nhất **1 hàng** bị loại: index 53, `doors=0`, tin Toyota Hiace Bonbanh `listing_id=7137497`; số cửa bằng 0 không hợp lý. Chi tiết nằm ở `data/v2/processed/invalid_values_removed.csv`. Các giá trị km bằng 0 được giữ vì có thể là xe mới.

## Ý nghĩa với mô hình và kết quả hiện tại

Tập được chia theo `group_id` bằng GroupShuffleSplit (80/20), giữ các tin cùng một xe về cùng phía: train **4.862**, test **1.200** sau khi bỏ một lỗi hard-rule. Ma trận có 108 cột sau one-hot/frequency encoding. Random Forest trên tập train đạt trên holdout: **MAE 141,5 triệu VND, RMSE 376,9 triệu VND, R² 0,841**. Đây là mốc trên một lần chia nhóm, chưa phải bảo đảm hiệu năng với nguồn dữ liệu mới. Bộ model CSV trong `data_for_model` có StandardScaler fit trên train; pipeline Random Forest raw và bộ feature importance trong `data_for_feature_importance` không scale. Feature importance được tính bằng bộ không scale.


### Thử nghiệm log và TransformedTargetRegressor trong preprocessing

Riêng `preprocessing.ipynb`, sau khi fit median trên train, áp dụng `log1p` cho `km_per_year`, `km` và `car_age`; các boxplot sau biến đổi được hiển thị trước bước scale. Sau đó StandardScaler được fit trên train cho 6 cột số cùng 2 cột frequency (`model`, `city`); các cột one-hot không scale. `preprocessing_for_feature_importance.ipynb` không áp dụng log hoặc StandardScaler.

`Y_train.csv` và `Y_test.csv` vẫn lưu `price_vnd` ở VND gốc. Mô hình thử nghiệm trong preprocessing bọc Random Forest bằng `TransformedTargetRegressor(log1p, expm1)`: wrapper biến đổi y trong lúc fit và trả dự đoán về VND trong `predict()`, nên bước gọi inference không cần tự gọi `expm1`. Trên holdout 1.200 hàng, mô hình thử nghiệm này đạt **MAE 146,4 triệu VND, RMSE 473,3 triệu VND, R² 0,749**. Các con số này thuộc thí nghiệm TTR trên ma trận đã scale; không gộp với kết quả pipeline Random Forest raw ở đoạn trên vì cách xử lý feature khác nhau. Model và metrics nằm tại `data/v2/processed/data_for_model/preprocessing_price_ttr_model.joblib` và `preprocessing_price_ttr_metrics.json`.

NMI loại ID, URL, group_id, title, cột hằng và cột toàn null; numeric được chia bin để so sánh với biến phân loại. NMI và Spearman hỗ trợ phát hiện liên hệ/đồng biến, nhưng feature importance và hiệu năng holdout mới là bước kiểm tra khả năng dự báo. Khi diễn giải, cần lưu ý dữ liệu thiếu theo nguồn có thể tạo tín hiệu nguồn thay vì đặc tính xe.
