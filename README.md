# Định giá ô tô cũ tại Việt Nam

Dự án cuối Module 3 của nhóm DUT AI dự đoán **giá rao bán bằng VND** từ thông tin xe. Giá giao dịch thực tế có thể khác giá rao. Nhóm so sánh hai baseline với Ridge Regression, Random Forest và LightGBM, sau đó chọn một ứng viên để tinh chỉnh.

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
| 3 | Random Forest | Diệu Hòa | `results/cv/random_forest.csv` |
| 4 | LightGBM | Trường Vũ | `results/cv/lightgbm.csv` |

1. Dùng [bộ xử lý đầu vào hiện có](src/car_inputs.py) trong pipeline của từng ứng viên. Mỗi người làm notebook riêng trong `notebooks/models/`. Khi thống nhất bộ xử lý mới, chạy lại các ứng viên.
2. Dùng chung [evaluate](src/evaluate.py) trên train theo GroupKFold 5 fold. Giữ nguyên index gốc và tên phương pháp trong bảng. Mỗi lần gọi sẽ lưu cả CSV tổng hợp và `results/cv/folds/<name>.csv`. Đưa cả hai file vào PR.
3. [04_Modeling.ipynb](notebooks/04_Modeling.ipynb) đối chiếu nhóm, dòng, nhãn và các điểm từng fold. Chỉ xếp hạng ba ứng viên theo MAPE khi đủ cả năm kết quả hợp lệ. Kiểm tra mã tiền xử lý trước khi tinh chỉnh.
4. Sau khi chốt cấu hình, [src/train.py](src/train.py) huấn luyện lại trên toàn bộ train, đánh giá test đúng một lần và lưu `backend/model/best_model.joblib` cùng `results/test_metrics.json`.
5. [05_Explainability.ipynb](notebooks/05_Explainability.ipynb) trình bày SHAP toàn cục, giải thích cho ít nhất một xe và phân tích sai số theo nhóm.

### Chạy lại các kết quả hiện có

```powershell
python -m src.baseline
python -m src.random_forest
python -m src.compare_models
```

Xem [notebook Random Forest](notebooks/models/04_random_forest.ipynb), [bảng so sánh](results/cv_results.csv) và [báo cáo rà leakage và thực nghiệm](report/model_evaluation.md). MAPE theo %, MAE và RMSE theo VND. Chạy lại lệnh so sánh khi có thêm điểm. Nếu chỉ có CSV tổng hợp cũ, chạy lại phương pháp đó bằng `evaluate` để xuất chi tiết từng fold.

## Rà nhóm xe và thử hồi quy tuyến tính mở rộng

Chạy từ thư mục gốc. Hai lệnh chỉ phân tích phần train của v1 sau khi gọi `split_by_car`.

```powershell
python -m data.audit_groups --out results/group_review.csv
python -m src.linear_experiment
```

- [Rà nhóm](data/audit_groups.py) liệt kê nhóm có thông số mâu thuẫn, nhóm nối bắc cầu vượt ngưỡng ghép trực tiếp và tin đơn thiếu km. Các cờ giúp chọn tin để đối chiếu. Mã giữ nguyên khóa nhóm, không xóa tin hoặc tự nhận diện xe theo giá mới.
- [Thử nghiệm](src/linear_experiment.py) dùng cùng 5 fold trên 2.760 tin train. [Bảng kết quả](results/linear_experiment.csv) tách riêng khỏi hai mốc gốc trong `results/cv`. MAPE dùng %, MAE và RMSE dùng VND. `negative_count` đếm giá âm trên các phần validation, mỗi tin được đếm một lần.
- [Bộ xử lý](src/car_inputs.py) nhận tên cột như `CarInput`. Khi học từ CSV, truyền thêm `crawled_at` để tính tuổi theo năm thu thập. Khi người dùng gửi xe qua API, tính tuổi theo năm hiện tại. Tuổi theo đời xe và km/năm chỉ là xấp xỉ. Không dùng giá xe mới, giá rao, URL hay mã nhóm làm biến đầu vào.
- Dùng `make_pipeline(build_car_preprocessor(), estimator)` để thử cùng cách biến đổi với mô hình khác. Khi gọi `evaluate`, truyền bảng thông số thô `train[CAR_COLUMNS]` và tham số riêng `crawled_at=train["crawled_at"]`. Giữ `group_id` bên ngoài bảng đặc trưng. Tên dòng xe được chuẩn hóa trước khi mã hóa. Median, cờ thiếu và các bộ mã hóa nằm trong pipeline từng fold.

Học log giá cùng thông số bổ sung giảm MAPE từ 56,76% xuống 17,22% trong CV. Thêm km/năm cho MAPE 17,12% nhưng làm RMSE tăng từ 516,27 lên 543,90 triệu đồng. Đây là kết quả thử nghiệm trên train, chưa chốt mô hình. CV tính đủ mọi dự đoán, kể cả giá bất hợp lý. API từ chối giá ngoài phạm vi lọc của v1 (50 triệu đến 20 tỷ đồng). Lệnh thử nghiệm không tạo `best_model.joblib`.

Khi báo cáo, ghi nhận tập test v1 đã từng được chấm thăm dò trong bước chọn đặc trưng. Chỉ dùng CV trên train để chọn và tinh chỉnh. Muốn đánh giá trên dữ liệu hoàn toàn chưa xem, cần một lô tin mới, độc lập theo nhóm xe, sau khi khóa cấu hình.

## Ứng dụng

Sau khi có pipeline đã lưu, chạy hai lệnh dưới đây trong hai terminal riêng từ thư mục gốc. Backend phải import được các hàm tạo đặc trưng trong `src/` khi nạp mô hình. Kiểm tra `/health` trước khi gọi `/predict`.

```powershell
uvicorn backend.main:app --reload --port 8000
streamlit run frontend/app.py
```

## Phân công và mốc bàn giao

| Thành viên | Phụ trách | Phần báo cáo |
|---|---|---|
| Diệu Hòa | Dữ liệu, GitHub, CV, baseline, Random Forest, rà leakage, so sánh, đánh giá cuối và kiểm thử demo | Experiments & Results, Conclusion & Limitations |
| Xuân Vũ | EDA, tiền xử lý, tạo và chọn đặc trưng, Ridge, SHAP và phân tích sai số | Methodology, giải thích mô hình và sai số |
| Trường Vũ | LightGBM, tuning, FastAPI, Streamlit, tích hợp và nộp bài | Introduction, Related Work, Abstract, ghép bài |

Xem [Timeline](https://docs.google.com/spreadsheets/d/1KOt-GQL7wwbte9N_7E7QbzDsAaenU6Obq3YaT94N2VY/edit?gid=696013183#gid=696013183) và [tài liệu đề tài](https://docs.google.com/document/d/1JrJCGz0Vc0IRAeZJh9wCr1WNIojhvUxF4q1pKZg2Pog/edit).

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
