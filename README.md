# Định giá ô tô cũ tại Việt Nam

Dự án cuối Module 3 của nhóm DUT AI dự đoán **giá rao bán bằng VND** từ thông tin xe. Giá giao dịch thực tế có thể khác giá rao. Nhóm so sánh hai baseline với Ridge Regression, Random Forest và LightGBM, sau đó chọn một ứng viên để tinh chỉnh.

## Dữ liệu v2

Trên nhánh `local/ml-v2`, xem [báo cáo mô hình và hướng dẫn chạy](results/v2/README.md). Ba lệnh dưới chỉ ghi vào `results/v2/`.

```powershell
python -m src.leakage_review
python -m src.compare_models
python -m src.sample_size
```

Đợt 24/12/2026 có [6.063 tin hợp lệ](data/v2/processed/cars_merged.csv) trong 5.297 nhóm xe ước tính. Bonbanh, Carpla và Muaban đã thu thập lại. Oto.com.vn bị ngắt kết nối. Có 5.222 tin có ngày đăng hợp lệ. Dữ liệu và điểm v1 vẫn giữ ở đường dẫn cũ.

[Hướng dẫn v2](data/v2/README.md) mô tả đợt thu thập mới, độ phủ ngày đăng và cách tái tạo CSV.
`year` là năm sản xuất. `posted_at` là ngày đăng do nguồn công bố, có thể là lần đăng lại.
`crawled_at` là ngày lấy dữ liệu. Tuổi xe trong tin bằng năm của `posted_at` trừ `year`. Thiếu ngày đăng thì dùng năm của `crawled_at`. Khi định giá qua API, dùng năm hiện tại.
Giữ riêng dữ liệu và kết quả theo phiên bản. Chia tập lại trên toàn bộ bản đã gộp trước khi làm EDA phục vụ mô hình.

## Dữ liệu v1

| Nguồn | Người thu thập | Số tin thô | Điểm bắt đầu |
|---|---|---:|---|
| Bonbanh | Diệu Hòa | 1.043 | [Xe đã qua sử dụng](https://bonbanh.com/oto-cu-da-qua-su-dung) |
| Oto.com.vn | Xuân Vũ | 800 | [Mua bán xe](https://oto.com.vn/mua-ban-xe) |
| Carpla | Tuấn Đạt | 850 | [Sitemap sản phẩm](https://carpla.vn/sitemap_product.xml) |
| Muaban | Trường Vũ | 800 | [Ô tô](https://muaban.net/o-to) |
| **Tổng** | | **3.493** | |

Bản v1 giữ lại **3.454 tin trong 3.165 nhóm xe**. Một nhóm gồm những tin có thể đăng bán cùng một xe. Các nhóm là ước lượng, có thể gộp nhầm hoặc bỏ sót tin đăng lại. Mẫu Carpla chỉ gồm xe đến đời 2024. Hai cột giá xe mới dành cho phiên bản sau và được loại khỏi đầu vào v1.

- [CSV đã gộp](data/processed/cars_merged.csv) dùng chung cho EDA, tiền xử lý và đánh giá.
- [Data dictionary](data/data_dictionary.md) mô tả từng cột, đơn vị, nguồn, tỷ lệ thiếu và cách xử lý.
- [Báo cáo chất lượng](data/data_quality_report.md) đối chiếu từng nguồn, lý do loại tin và số nhóm nghi đăng lại.

## Luồng chạy và cấu trúc repo

```mermaid
flowchart LR
    A["data/collection → data/raw"] --> B["data/merge_sources.py"]
    B --> C["data/processed/cars_merged.csv"]
    C --> D["data/profile_dataset.py"]
    C --> E["src/splitting.py"]
    E -->|Train| F["notebooks/01–04 và src/evaluate.py"]
    F --> G["results/cv và cấu hình đã chọn"]
    G --> H["src/train.py"]
    E -->|Test một lần| H
    H --> I["notebooks/05 và src/explain.py"]
    H --> J["backend/main.py"]
    J --> K["frontend/app.py"]
```

Các notebook trong [notebooks](notebooks/) mô tả từng bước phân tích. Mã tái sử dụng nằm ở [src](src/), kiểm thử ở [tests](tests/), điểm đánh giá ở [results/cv](results/cv/) và báo cáo cuối ở [report](report/).

| Công việc | File trong `src/` | Notebook trình bày |
|---|---|---|
| Chia nhóm, tiền xử lý | `splitting.py`, `preprocessing.py` | 01, 02 |
| Tạo và chọn đặc trưng | `features.py`, `feature_selection.py` (đang ở PR #11) | 03 |
| Hai mốc baseline | `baseline.py` | 04 |
| Ba mô hình ứng viên | `ridge.py`, `random_forest.py`, `lightgbm.py` | 04 |
| Kiểm tra rò rỉ, chấm CV và so sánh | `leakage_review.py`, `evaluate.py`, `compare_models.py` | 04 |
| Tinh chỉnh và huấn luyện cuối | `tuning.py`, `train.py` | 04 |
| Giải thích dự đoán và phân tích sai số | `explain.py`, `error_analysis.py` | 05 |

Mã tái sử dụng cho feature engineering và preprocessing được đặt trong `src/`, gồm `src/build_processor.py` cho xử lý X/Y và `src/preprocessing.py` cho model/backend. Notebook preprocessing dùng StandardScaler; notebook feature importance không dùng scaler.


## Dataset và notebooks v2

CSV cập nhật là [`data/v2/processed/cars_merged.csv`](data/v2/processed/cars_merged.csv). Chạy lần lượt `feature_engineering.ipynb`, `eda_data.ipynb`, `preprocessing.ipynb`, `preprocessing_for_feature_importance.ipynb`, `feature_selection.ipynb` trong `data/data_processing/`. Hướng dẫn và số liệu EDA nằm trong [Insight.md](data/data_processing/Insight.md) và [PipeLineDataProcessing.md](data/data_processing/PipeLineDataProcessing.md). `preprocessing.ipynb` log1p `km_per_year`, `km`, `car_age`, dùng StandardScaler và TransformedTargetRegressor tại `data/v2/processed/data_for_model/`; `preprocessing_for_feature_importance.ipynb` không log và xuất bộ không scale riêng tại `data/v2/processed/data_for_feature_importance/`. `group_id` chỉ phục vụ chia nhóm và không nằm trong X/Y.

## Tái tạo dữ liệu

Chạy từ thư mục gốc của repo trong PowerShell. Chọn kernel cùng môi trường khi mở notebook.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m data.merge_sources
python -m data.profile_dataset
python -m pytest -q
```

Bốn CSV trong [data/raw](data/raw/) đã có trong repo. Lệnh gộp chuẩn hóa các trường, lọc tin, bỏ trùng theo `(source, listing_id)` và thêm `group_id`. Lệnh tiếp theo kiểm tra CSV khớp với kết quả gộp rồi cập nhật cả hai tài liệu. Nếu dữ liệu thô thay đổi, chạy lại hai lệnh theo đúng thứ tự và đối chiếu số tin trước khi công bố bản mới.

Khi cần thu thập bổ sung, xem [mã nguồn crawler](data/collection/). Tuân thủ robots.txt, nghỉ 1,5–3 giây giữa các request, dừng khi bị từ chối truy cập và không lưu thông tin người bán.

Xem tùy chọn của từng crawler trước khi chạy. Chỉ cần các CSV có sẵn để tái tạo bản v1.

```powershell
python -m data.collection.crawl_bonbanh --help
python -m data.collection.crawl_muaban --help
python -m data.collection.crawl_otocomvn --help
python -m data.collection.crawl_carpla --help
```

## EDA và cách chia tập

Dùng [split_by_car](src/splitting.py) với `GroupShuffleSplit` và seed 42. Dành riêng 20% nhóm xe cho đánh giá cuối. Tỷ lệ này áp dụng theo nhóm, nên số tin ở mỗi tập có thể thay đổi.

```python
import pandas as pd
from src.splitting import split_by_car

df = pd.read_csv("data/processed/cars_merged.csv", dtype={"listing_id": "string"})
train_df, test_df = split_by_car(df)
assert set(train_df["group_id"]).isdisjoint(test_df["group_id"])
print(len(train_df), len(test_df))  # 2760 694
```

[01_EDA.ipynb](notebooks/01_EDA.ipynb) chỉ sử dụng `train_df` cho biểu đồ và nhận xét. Mọi bước học từ dữ liệu như điền thiếu, encoding và scaling nằm trong pipeline và chỉ fit trên phần huấn luyện của mỗi fold. Loại `price_vnd`, mã tin, URL, `group_id` và mọi biến chứa giá rao khỏi bộ đặc trưng.

## Kế hoạch mô hình và đánh giá

| # | Phương pháp | Người làm | Kết quả CV dự kiến |
|---|---|---|---|
| 1 | Baseline gồm DummyRegressor (trung vị) và LinearRegression | Diệu Hòa | `results/cv/dummy_median.csv`, `results/cv/linear_regression.csv` |
| 2 | Ridge Regression | Xuân Vũ | `results/cv/ridge.csv` |
| 3 | Random Forest | Tuấn Đạt | `results/cv/random_forest.csv` |
| 4 | LightGBM | Trường Vũ | `results/cv/lightgbm.csv` |

1. Tạo đặc trưng trong [src/features.py](src/features.py) và tiền xử lý trong [src/preprocessing.py](src/preprocessing.py) để có thể dùng lại khi triển khai. Notebook riêng trong `notebooks/models/` chỉ cần khi có thử nghiệm cần minh họa.
2. Dùng cùng [hàm evaluate](src/evaluate.py) với GroupKFold 5 fold trên tập train. Ghi trung bình và độ lệch chuẩn của MAPE (%), MAE (VND), RMSE (VND) và R². Mỗi phương pháp ghi một CSV riêng.
3. [04_Modeling.ipynb](notebooks/04_Modeling.ipynb) tổng hợp điểm, chọn một ứng viên theo MAPE và tinh chỉnh bằng CV. Lưu bảng so sánh và cấu hình đã chọn vào `results/`.
4. Sau khi chốt cấu hình, [src/train.py](src/train.py) huấn luyện lại trên toàn bộ train, đánh giá test đúng một lần và lưu `backend/model/best_model.joblib` cùng `results/test_metrics.json`.
5. [05_Explainability.ipynb](notebooks/05_Explainability.ipynb) trình bày SHAP toàn cục, giải thích cho ít nhất một xe và phân tích sai số theo nhóm.

## Rà nhóm xe và thử hồi quy tuyến tính mở rộng

Chạy từ thư mục gốc. Hai lệnh chỉ phân tích phần train của v1 sau khi gọi `split_by_car`.

```powershell
python -m data.audit_groups --out results/group_review.csv
python -m src.linear_experiment
```

- [Rà nhóm](data/audit_groups.py) liệt kê nhóm có thông số mâu thuẫn, nhóm nối bắc cầu vượt ngưỡng ghép trực tiếp và tin đơn thiếu km. Các cờ giúp chọn tin để đối chiếu. Mã giữ nguyên khóa nhóm, không xóa tin hoặc tự nhận diện xe theo giá mới.
- [Thử nghiệm](src/linear_experiment.py) dùng cùng 5 fold trên 2.760 tin train. [Bảng kết quả](results/linear_experiment.csv) tách riêng khỏi hai mốc gốc trong `results/cv`. MAPE dùng %, MAE và RMSE dùng VND. `negative_count` đếm giá âm trên các phần validation, mỗi tin được đếm một lần.
- [Pipeline chung](src/preprocessing.py) nhận dữ liệu xe thô, tạo feature qua `src/features.py`, fit imputer/encoder cùng estimator; backend nạp pipeline này để dự đoán. Tuổi xe dựa vào posted_at, fallback crawled_at; request API thiếu ngày dùng năm hiện tại.
- Dùng `build_model_pipeline(estimator, use_standard_scaler=...)` để thử mô hình khác trên dòng dữ liệu thô. Giữ `group_id` bên ngoài X; mỗi fold fit imputer, one-hot và frequency mapping riêng trong pipeline.

Học log giá cùng thông số bổ sung giảm MAPE từ 56,76% xuống 17,22% trong CV. Thêm km/năm cho MAPE 17,12% nhưng làm RMSE tăng từ 516,27 lên 543,90 triệu đồng. Đây là kết quả thử nghiệm trên train, chưa chốt mô hình. CV tính đủ mọi dự đoán, kể cả giá bất hợp lý. API từ chối giá ngoài phạm vi lọc của v1 (50 triệu đến 20 tỷ đồng). Lệnh thử nghiệm không tạo `best_model.joblib`.

Khi báo cáo, ghi nhận tập test v1 đã từng được chấm thăm dò trong bước chọn đặc trưng. Chỉ dùng CV trên train để chọn và tinh chỉnh. Muốn đánh giá trên dữ liệu hoàn toàn chưa xem, cần một lô tin mới, độc lập theo nhóm xe, sau khi khóa cấu hình.

## Ứng dụng

Sau khi có pipeline đã lưu, chạy hai lệnh dưới đây trong hai terminal riêng từ thư mục gốc. Backend phải import được các hàm tạo đặc trưng trong `src/` khi nạp mô hình. Kiểm tra `/health` trước khi gọi `/predict`.

```powershell
uvicorn backend.main:app --reload --port 8000
streamlit run frontend/app.py
```

## Phân công và mốc bàn giao ban đầu

Bảng dưới lưu kế hoạch bốn thành viên. Với v2, dùng timeline ba thành viên của nhóm để theo dõi công việc. Diệu Hòa phụ trách thêm Random Forest và so sánh mô hình, Xuân Vũ phụ trách EDA.

| Thành viên | Phụ trách | Phần báo cáo |
|---|---|---|
| Diệu Hòa | Gộp dữ liệu, data dictionary, kiểm tra chất lượng, GitHub, CV, baseline và review leakage | Experiments & Results, Conclusion & Limitations |
| Xuân Vũ | Preprocessing, Feature Engineering, Ridge và SHAP | Methodology, giải thích mô hình |
| Trường Vũ | LightGBM, FastAPI, Streamlit, tích hợp và nộp bài | Introduction, ghép bài |
| Tuấn Đạt | EDA, Random Forest, tuning, đánh giá test, phân tích sai số và kiểm thử ứng dụng | Related Work, Abstract, phân tích sai số |

Xem [Timeline 4 người](https://docs.google.com/spreadsheets/d/1KOt-GQL7wwbte9N_7E7QbzDsAaenU6Obq3YaT94N2VY/edit?gid=26121404#gid=26121404) và [tài liệu đề tài](https://docs.google.com/document/d/1JrJCGz0Vc0IRAeZJh9wCr1WNIojhvUxF4q1pKZg2Pog/edit).

| Hạn | Đầu ra |
|---|---|
| 15/12/2026 | Dataset v1 và tài liệu dữ liệu |
| 17/12/2026 | Khung CV và hai baseline |
| 25/12/2026 | Bảng điểm CV và ứng viên được chọn |
| 27/12/2026 | Cấu hình sau tuning |
| 28/12/2026 | Kết quả test cuối và mô hình đã lưu |
| 10/01/2027 | Hoàn thiện repo và báo cáo PDF |
| 13/01/2027 | Nộp repo và báo cáo |

## Quy ước Git

- Mỗi người làm trên nhánh riêng: `crawl/<nguồn>`, `feat/<mảng>`, `model/<mô hình>`.
- Tạo Pull Request; được review rồi mới gộp vào `main`.
- Commit dữ liệu CSV trong `data/raw/`, `data/processed/` cùng PR (không dùng Drive). Không commit file lớn hơn 50 MB và file `.env`.
