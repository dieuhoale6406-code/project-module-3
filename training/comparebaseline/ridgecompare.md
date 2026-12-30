# SO SÁNH MÔ HÌNH RIDGE VỚI CÁC BASELINE (5-FOLD CV TRÊN TẬP TRAIN V2)

- **Ngày cập nhật**: 2026-12-30 21:55:20
- **Nguồn dữ liệu so sánh**:
  - Baseline v2: `results/v2/cv_results.csv` và `results/v2/cv/folds/*.csv`
  - Ridge (`alpha = 1.0`, `log1p`/`expm1`, train trên `data/v2/processed/data_for_model/` với **One-Hot Encoding cho cả `model` và `city`**, `min_frequency=3`, `325` cột): `results/cv/ridge.csv` và `results/cv/folds/ridge.csv`
- **Tính đồng nhất 5 fold**: Cùng tập train **4.856 dòng / 4.237 nhóm xe** và cùng cách chia 5-fold `GroupKFold` (khớp 100% `n_train`, `n_valid`, `valid_groups` trên cả 5 fold: `972/971/971/971/971` tin validation).

---

## 1. Bảng so sánh tổng hợp trên 5-fold GroupKFold CV

*(Đơn vị: MAPE theo %, MAE & RMSE theo triệu VND, R² không đơn vị)*

| Mô hình | MAPE (%) | MAE (triệu VND) | RMSE (triệu VND) | R² |
|---|---:|---:|---:|---:|
| Baseline 1: `dummy_median` (trung vị) | 61.28 ± 4.18 | 434.04 ± 21.48 | 941.83 ± 108.33 | -0.0726 ± 0.0067 |
| Đối chiếu: `linear_regression` (giá gốc) | 59.95 ± 3.00 | 355.07 ± 14.33 | 697.80 ± 89.10 | 0.4105 ± 0.0525 |
| Đối chiếu: `linear_specs` (mở rộng, giá gốc) | 42.04 ± 2.50 | 217.65 ± 12.93 | 501.69 ± 99.40 | 0.6934 ± 0.0807 |
| Baseline 2: `linear_regression_log` (cơ bản, log giá) | 35.90 ± 1.52 | 291.53 ± 16.33 | 635.79 ± 94.47 | 0.5091 ± 0.0772 |
| Ridge bản cũ (`alpha = 0.1`, Frequency Encoding `model`/`city`, 108 cột) | 24.57 ± 0.77 | 212.93 ± 15.45 | 512.79 ± 86.94 | 0.6809 ± 0.0622 |
| Mốc cần vượt: `linear_specs_log` (mở rộng, log giá) | 16.51 ± 1.60 | 137.78 ± 12.64 | 376.44 ± 111.63 | 0.8240 ± 0.0866 |
| Tham chiếu: `random_forest` (log giá) | 15.98 ± 0.97 | 132.11 ± 13.16 | 382.79 ± 108.61 | 0.8211 ± 0.0740 |
| **Ridge bản mới (`alpha = 1.0`, One-Hot `model`/`city`, 325 cột)** | **15.25 ± 1.29** | **135.94 ± 11.91** | **405.39 ± 118.21** | **0.7945 ± 0.0972** |

---

## 2. Mức chênh lệch (Delta = Ridge bản mới − Baseline)

*(Với MAPE, MAE, RMSE: số âm là Ridge tốt hơn; với R²: số dương là Ridge tốt hơn)*

| Cặp so sánh | Δ MAPE | Δ MAE (triệu VND) | Δ RMSE (triệu VND) | Δ R² |
|---|---:|---:|---:|---:|
| Ridge vs Baseline 1 (`dummy_median`) | -46.03% | -298.10 | -536.44 | +0.8672 |
| Ridge vs Baseline 2 (`linear_regression_log`) | -20.65% | -155.59 | -230.40 | +0.2855 |
| Ridge vs Mốc cần vượt (`linear_specs_log`) | -1.26% | -1.84 | +28.95 | -0.0295 |
| Ridge vs Tham chiếu (`random_forest`) | -0.73% | +3.83 | +22.60 | -0.0266 |
| Ridge mới vs Ridge cũ (Freq Encoding) | -9.32% | -76.98 | -107.40 | +0.1136 |

---

## 3. Đối chiếu từng fold (5-fold CV)

| Fold | `dummy_median` MAPE | `linear_regression_log` MAPE | **Ridge MAPE** | `linear_specs_log` MAPE | `linear_regression_log` R² | **Ridge R²** |
|---|---:|---:|---:|---:|---:|---:|
| Fold 1 (972 tin) | 64.31% | 36.89% | **16.52%** | 18.26% | 0.4785 | **0.7436** |
| Fold 2 (971 tin) | 60.23% | 36.46% | **16.07%** | 17.41% | 0.4563 | **0.8308** |
| Fold 3 (971 tin) | 54.35% | 32.98% | **13.12%** | 14.48% | 0.4212 | **0.6296** |
| Fold 4 (971 tin) | 60.85% | 37.19% | **14.40%** | 14.67% | 0.5515 | **0.8875** |
| Fold 5 (971 tin) | 66.65% | 35.99% | **16.13%** | 17.72% | 0.6378 | **0.8811** |

- **Số fold Ridge bản mới thắng (MAPE / MAE / RMSE / R²)**:
  - So với **Baseline 1 (`dummy_median`)**: **5/5**, **5/5**, **5/5**, **5/5**
  - So với **Baseline 2 (`linear_regression_log`)**: **5/5**, **5/5**, **5/5**, **5/5**
  - So với **Mốc cần vượt (`linear_specs_log`)**: **5/5**, **3/5**, **0/5**, **0/5**
  - So với **Random Forest (`random_forest`)**: **4/5**, **2/5**, **2/5**, **2/5**

---

## 4. Kết quả bổ sung trên tập test của Ridge bản mới (`1.207` dòng)

- Từ `results/test_model/ridge_test_metrics.json`:
  - **MAPE**: `15.01%` *(bản cũ: `25.54%`)*
  - **MAE**: `142.69 triệu VND` *(bản cũ: `217.16 triệu VND`)*
  - **RMSE**: `482.17 triệu VND` *(bản cũ: `514.10 triệu VND`)*
  - **R²**: `0.7494` *(bản cũ: `0.7151`)*

---

## 5. Phân tích tác động của One-Hot Encoding & hạn chế của bản Frequency Encoding cũ

1. **Cải thiện vượt bậc khi chuyển `model` và `city` từ Frequency Encoding sang One-Hot Encoding (`min_frequency=3`)**:
   - Trên 5-fold CV: **MAPE giảm mạnh từ `24,57%` → `15,25%`** (−9,32 điểm %), **MAE giảm từ `212,93` → `135,94 triệu VND`** (−76,98 triệu), **RMSE giảm từ `512,79` → `405,39 triệu VND`**, **R² tăng từ `0,6809` → `0,7945`**.
   - Vượt cả 2 baseline chính ở **5/5 fold** trên mọi chỉ số, đồng thời **vượt mốc `linear_specs_log` (`16,51%`) và `random_forest` (`15,98%`) về MAPE** (`15,25%`).
2. **Vì sao bản cũ dùng Frequency Encoding cho cột `model` có hiệu suất thấp**:
   - **Mất thông tin phân khúc giá (đụng độ giữa xe sang hiếm và xe rẻ hiếm)**: Xe siêu sang ít tin rao (như Mercedes G63 ~10 tỷ) và xe cũ đời sâu ít người bán (~200 triệu) có cùng tần suất rất nhỏ (`~0,001`), nên mô hình không tách được mặt bằng giá.
   - **Ép mô hình tuyến tính học quan hệ đơn điệu không có thật**: `w_model * freq(model)` bắt buộc giả định *"xe càng phổ biến thì giá càng tăng/giảm đều"*, sai với thực tế thị trường xe cũ.
   - **Lãng phí thế mạnh điều chuẩn L2 của Ridge**: Khi chuyển sang One-Hot Encoding (`min_frequency=3`), mỗi dòng xe có trọng số riêng để học đúng giá nền, và phạt L2 (`alpha = 1.0`) kiểm soát tốt việc overfit trên `325` cột.
3. **Lưu ý kỹ thuật cần ghi nhận**:
   - Do bộ `data_for_model/` xuất thành 4 file CSV tĩnh trước khi chia 5 fold CV (scaler/imputer/one-hot fit 1 lần trên toàn bộ `X_train`), điểm CV có thể lạc quan nhẹ so với việc fit lại `OneHotEncoder` + `StandardScaler` độc lập trong từng fold như `src/evaluate.py` bên `main`. Tuy nhiên kết quả trên tập holdout `test` hoàn toàn độc lập (`MAPE 15.01%`, `R² 0.7494`) đã xác nhận mức cải thiện là thực chất.
