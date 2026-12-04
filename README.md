# project-module-3: Định giá ô tô cũ tại Việt Nam

Project cuối Module 3 (DUT AI): Data Science & Machine Learning cơ bản.

## Mô tả đề tài

**Bài toán:** hồi quy, dự đoán giá rao bán (VND) của ô tô đã qua sử dụng từ hãng, dòng xe, năm sản xuất, số km, xuất xứ, nhiên liệu, dung tích, hộp số, kiểu dáng, số chỗ, tỉnh/thành.

**Ý nghĩa:** người mua và người bán xe cũ thường không biết giá "hợp lý" của một chiếc xe. Hệ thống cho người dùng nhập thông tin xe và nhận về giá ước tính, khoảng giá tham khảo và những yếu tố ảnh hưởng nhiều nhất tới giá.

**Dữ liệu:** nhóm tự thu thập từ 5 nguồn tin rao bán xe cũ tại Việt Nam (mục tiêu ≥ 1.000 dòng sau làm sạch). Giá niêm yết xe mới có thể dùng làm đầu vào nếu tra được theo phiên bản và thời điểm. Tỷ lệ giá rao / giá xe mới dùng cho EDA vì công thức chứa biến mục tiêu.

**Hệ thống:** crawler → gộp và làm sạch → EDA → Pipeline tiền xử lý + mô hình (so sánh baseline với Ridge, KNN, Random Forest, Gradient Boosting bằng GroupKFold, tuning) → giải thích bằng SHAP → API FastAPI → giao diện Streamlit.

Tài liệu hiện hành của nhóm gồm [Google Doc](https://docs.google.com/document/d/1JrJCGz0Vc0IRAeZJh9wCr1WNIojhvUxF4q1pKZg2Pog/edit) và bản tổng hợp trong `docs-nhom/`:

- `de-tai-dinh-gia-o-to-cu.docx`: đề tài, nguồn dữ liệu, lược đồ cột chung
- `phan-cong-nhom-project-module-3.docx`: bản phân công lưu trữ
- `huong-dan-chi-tiet-luong-du-an.docx`: bản hướng dẫn lưu trữ

## Nguồn dữ liệu

| Nguồn | URL bắt đầu |
|---|---|
| Bonbanh | https://bonbanh.com/oto-cu-da-qua-su-dung |
| Oto.com.vn | https://oto.com.vn/mua-ban-xe-cu |
| Carpla | https://carpla.vn/mua-xe/xe-cu |
| Muaban | https://muaban.net/o-to |
| Chợ Tốt Xe (API JSON) | https://gateway.chotot.com/v1/public/ad-listing?cg=2010 |
| Bảng giá xe mới (bổ trợ) | https://oto.com.vn/bang-gia-xe-o-to |

Với Chợ Tốt Xe, lấy danh mục ô tô (`cg=2010`), chỉ giữ xe cũ (`condition_ad=1`). Đối chiếu giá theo VND, số km từ `mileage_v2` và bảng mã của hộp số, nhiên liệu trước khi gộp dữ liệu.

Quy tắc khi cào: tuân thủ robots.txt, nghỉ 1,5–3 giây giữa các request, **không lưu thông tin người bán**.

## Cấu trúc thư mục

```text
project-module-3/
├── data/
│   ├── collection/
│   │   ├── common.py          # lược đồ cột chung, request lịch sự, ghi CSV
│   │   ├── crawl_bonbanh.py   # crawler mẫu: trang danh sách + trang chi tiết
│   │   ├── crawl_muaban.py, crawl_otocomvn.py, crawl_carpla.py, crawl_chotot.py
│   │   └── crawl_new_price.py # bảng giá xe mới (dữ liệu bổ trợ)
│   ├── merge_sources.py       # gộp + làm sạch các file raw
│   ├── raw/                   # <nguồn>_raw.csv, new_price.csv (commit lên git)
│   └── processed/             # cars_merged.csv
├── src/                       # code dùng chung cho notebook, train.py và backend
│   ├── features.py            # add_features(): car_age, km_per_year, ...
│   ├── preprocessing.py       # build_preprocessor(): ColumnTransformer
│   ├── splitting.py           # chia train/test theo group_id của xe
│   ├── evaluate.py            # evaluate(): GroupKFold + metric dùng chung cho mọi mô hình
│   ├── train.py               # huấn luyện mô hình cuối, lưu best_model.joblib
│   └── explain.py             # explain_one(): top đặc trưng bằng SHAP
├── notebooks/                 # 01_EDA … 05_Explainability (gọi hàm từ src/)
│   └── models/                # 04_<mô hình>.ipynb: mỗi người một notebook mô hình
├── models/                    # *_default.joblib, *_tuned.joblib (trước/sau tuning)
├── results/                   # cv_results.csv (bảng tổng), best_params.json, before_after.csv, test_metrics.json
│   └── cv/                    # <mô hình>.csv: kết quả CV của từng mô hình
├── backend/                   # FastAPI: main.py, schemas.py, model/best_model.joblib
├── frontend/                  # Streamlit: app.py
├── tests/                     # test parser, test API, test sườn dự án
├── report/                    # Final_Report.pdf
├── presentation/              # Demo_Slides.pdf
└── docs-nhom/                 # tài liệu nội bộ của nhóm (docx)
```

## Luồng chạy

```mermaid
flowchart TD
    A["data/collection/crawl_*.py"] -->|"data/raw/*_raw.csv"| B["data/merge_sources.py"]
    B -->|"data/processed/cars_merged.csv"| C["notebooks/01–05"]
    S["src/features.py + src/preprocessing.py"] -.->|import| C
    S -.->|import| T["src/train.py"]
    C -->|"results/best_params.json"| T
    T -->|"backend/model/best_model.joblib"| D["backend/main.py (FastAPI)"]
    E["src/explain.py"] -.->|import| D
    F["frontend/app.py (Streamlit)"] -->|"POST /predict"| D
```

| Bước | File | Đọc | Làm gì | Ghi ra |
|---|---|---|---|---|
| 1 | `data/collection/crawl_<nguồn>.py` | HTML hoặc API JSON | Đọc danh sách tin (và trang chi tiết nếu cần), tách thuộc tính theo lược đồ cột chung | `data/raw/<nguồn>_raw.csv` |
| 2 | `data/merge_sources.py` | Các file raw, `new_price.csv` | Chuẩn hoá giá trị, bỏ trùng, lọc tin lỗi, bổ sung thông số theo (hãng, dòng), tạo `group_id` | `data/processed/cars_merged.csv` |
| 3 | `notebooks/01_EDA.ipynb` | `cars_merged.csv` | Biểu đồ, insight; không thay đổi dữ liệu | Hình trong notebook |
| 4 | `src/features.py`, `src/preprocessing.py` | (thư viện) | Định nghĩa hàm tạo đặc trưng và bộ tiền xử lý dùng chung | — |
| 5 | `notebooks/02`, `03` | `cars_merged.csv` + `src/` | Tách test 20%, thử tiền xử lý và đặc trưng, so sánh CV | Kết luận chọn đặc trưng |
| 6a | `notebooks/models/04_<mô hình>.ipynb` | `cars_merged.csv` + `src/` | Mỗi người dựng Pipeline cho mô hình của mình, chấm điểm bằng `src/evaluate.py`, tuning | `results/cv/<mô hình>.csv`, `models/<mô hình>_{default,tuned}.joblib` |
| 6b | `notebooks/04_Modeling.ipynb` | `results/cv/*.csv` | Gộp kết quả, so sánh các mô hình, chọn mô hình tốt nhất | `results/cv_results.csv`, `results/best_params.json`, `results/before_after.csv` |
| 7 | `src/train.py` | `cars_merged.csv`, `best_params.json` | Huấn luyện lại trên toàn bộ train, đánh giá test đúng 1 lần | `backend/model/best_model.joblib`, `results/test_metrics.json` |
| 8 | `notebooks/05_Explainability.ipynb` | `best_model.joblib` | SHAP toàn cục/cục bộ, phân tích sai số | Hình cho báo cáo |
| 9 | `backend/main.py` | `best_model.joblib`, `test_metrics.json` | Nạp mô hình khi khởi động; `/predict` kiểm tra input bằng `schemas.py`, dự đoán, tính khoảng giá, gọi `src/explain.py` lấy top đặc trưng | JSON trả về |
| 10 | `frontend/app.py` | Người dùng nhập | Gửi form tới `/predict`, hiển thị giá, khoảng giá, biểu đồ đặc trưng | Giao diện |

**Lưu ý quan trọng:** hàm tạo đặc trưng phải nằm trong `src/`, không viết trong notebook. File `best_model.joblib` lưu cả Pipeline, nên khi backend nạp mô hình, Python cần import được đúng hàm đó; hàm định nghĩa trong notebook sẽ làm backend lỗi khi nạp.

## Lệnh chạy hệ thống

Tạo môi trường (Windows):

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Để chạy năm notebook trong IDE, chọn kernel Python ở `.venv\Scripts\python.exe`. Đầu vào của các notebook là `data/processed/cars_merged.csv`. Phần giải thích mô hình cần thêm `backend/model/best_model.joblib`.

Hai crawler đã có phần triển khai. Chạy từ thư mục gốc của repo:

```bash
python -m data.collection.crawl_bonbanh  --pages 60 --out data/raw/bonbanh_raw.csv   # ~1.000 dòng, ~45 phút; thêm --no-detail để chạy nhanh
python -m data.collection.crawl_chotot --pages 100 --out data/raw/chotot_raw.csv
```

Các lệnh sau dành cho giai đoạn nhóm hoàn thiện parser Muaban, Oto.com.vn, Carpla và bảng giá xe mới:

```bash
python -m data.collection.crawl_muaban   --pages 100 --out data/raw/muaban_raw.csv
python -m data.collection.crawl_otocomvn --pages 100 --out data/raw/otocomvn_raw.csv
python -m data.collection.crawl_carpla   --pages 100 --out data/raw/carpla_raw.csv
python -m data.collection.crawl_new_price --out data/raw/new_price.csv
```

Các bước gộp dữ liệu, tạo đặc trưng, tiền xử lý, huấn luyện và SHAP đang có sườn cho từng thành viên. Sau khi triển khai các hàm và chọn được tham số ở notebook 04, dùng:

```bash
python -m data.merge_sources
python -m src.train
```

Chạy test:

```bash
pytest
```

Chạy ứng dụng, mỗi lệnh ở một terminal riêng:

```bash
uvicorn backend.main:app --reload --port 8000
streamlit run frontend/app.py
```

## Phần mô hình: mỗi người một mô hình

Theo mục 3.4 của tài liệu đề tài, mỗi thành viên phụ trách một mô hình để ai cũng học phần modeling:

| # | Mô hình | Người làm | Tham số chính cần tune | Notebook | Kết quả |
|---|---|---|---|---|---|
| 1 | Baseline: DummyRegressor (trung vị) + LinearRegression; kèm `src/evaluate.py` | Diệu Hòa | (không tune) | `04_baseline.ipynb` | `results/cv/baseline.csv` |
| 2 | Ridge Regression | Xuân Vũ | `alpha` | `04_ridge.ipynb` | `results/cv/ridge.csv` |
| 3 | K-Nearest Neighbors | Trường Vũ | `n_neighbors`, `weights` | `04_knn.ipynb` | `results/cv/knn.csv` |
| 4 | Random Forest | Tuấn Đạt | `n_estimators`, `max_depth`, `min_samples_leaf` | `04_random_forest.ipynb` | `results/cv/random_forest.csv` |
| 5 | Gradient Boosting (LightGBM / XGBoost) | Thúc Toàn | `learning_rate`, `num_leaves`/`max_depth`, `n_estimators`, `subsample` | `04_gradient_boosting.ipynb` | `results/cv/gradient_boosting.csv` |
| 6 | SVR, kernel RBF (tuỳ chọn) | Diệu Hòa | `C`, `epsilon`, `gamma` | `04_svr.ipynb` | `results/cv/svr.csv` |

Notebook nằm trong `notebooks/models/`; mô hình lưu ở `models/<mô hình>_default.joblib` và `models/<mô hình>_tuned.joblib`.

Quy tắc để không conflict:

- Mỗi người chỉ sửa notebook và file kết quả của mô hình mình.
- File dùng chung có một chủ: `src/preprocessing.py` (Xuân Vũ), `src/evaluate.py` và `notebooks/04_Modeling.ipynb` (Diệu Hòa). Muốn sửa thì mở PR cho chủ file duyệt.
- Mọi mô hình dùng `make_pipeline(build_preprocessor(), <mô hình>)` và chấm điểm bằng `evaluate()`: cùng GroupKFold 5 fold, cùng MAPE/MAE/RMSE/R².
- Tuning dùng cùng GroupKFold; chỉ dùng tập train, không chạm tập test.
- Sau khi 5 mô hình xong, Tuấn Đạt chọn mô hình tốt nhất và đánh giá test đúng 1 lần.

## Phân công thành viên

| Thành viên | Thu thập dữ liệu | Pipeline / ứng dụng | Phần báo cáo |
|---|---|---|---|
| Trường Vũ (Leader) | Muaban | Điều phối, báo cáo mentor; Mô hình 3 (KNN); Backend FastAPI, Streamlit | Introduction, ghép bài |
| Diệu Hòa | Bonbanh | Gộp dữ liệu, quản lý GitHub; `src/evaluate.py`, Mô hình 1 (Baseline), Mô hình 6 (SVR, tuỳ chọn); review leakage | Experiments & Results, Conclusion & Limitations |
| Xuân Vũ | Oto.com.vn | Data dictionary; Preprocessing, Feature Engineering; Mô hình 2 (Ridge) | Methodology |
| Tuấn Đạt | Carpla | EDA; Mô hình 4 (Random Forest); chọn mô hình tốt nhất + đánh giá test; kiểm thử demo | Related Work, Abstract |
| Thúc Toàn | Chợ Tốt Xe (API), bảng giá xe mới | Mô hình 5 (Gradient Boosting); Explainability (SHAP), phân tích sai số; top features trong API | Experiments: mục giải thích mô hình & sai số |

Chi tiết từng việc, thời hạn và trạng thái: xem [Google Sheet phân công của nhóm](https://docs.google.com/spreadsheets/d/1KOt-GQL7wwbte9N_7E7QbzDsAaenU6Obq3YaT94N2VY/edit).

## Lịch thực hiện (hạn báo cáo: 13/01/2027)

| Thời gian | Mốc |
|---|---|
| 26/11 – 08/12 | Cài môi trường; mỗi người cào 1 nguồn (≥ 800 dòng) |
| 09/12 – 13/12 | Gộp dữ liệu, data dictionary |
| 14/12 – 19/12 | EDA và 3 insight |
| 18/12 – 26/12 | Tiền xử lý và Feature Engineering trong Pipeline |
| 24/12 – 31/12 | Mỗi người một mô hình (Baseline, Ridge, KNN, Random Forest, Gradient Boosting) với GroupKFold và tuning |
| 31/12 – 09/01 | Chọn mô hình tốt nhất, đánh giá test; SHAP, phân tích sai số; nối mô hình thật vào API và giao diện |
| 02/01 – 11/01 | Báo cáo NCKH 6 phần |
| 08/01 – 12/01 | Slide, tổng duyệt demo (≤ 10 giây/lần dự đoán), luyện Q&A |
| 13/01 | Báo cáo kết quả |

## Quy ước Git

- Mỗi người làm trên nhánh riêng: `crawl/<nguồn>`, `feat/<mảng>`, `model/<mô hình>`.
- Tạo Pull Request; được review rồi mới gộp vào `main`.
- Commit dữ liệu CSV trong `data/raw/`, `data/processed/` cùng PR (không dùng Drive). Không commit file lớn hơn 50 MB và file `.env`.
