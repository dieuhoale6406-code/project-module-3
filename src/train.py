"""Huấn luyện mô hình CUỐI CÙNG và lưu cho backend (chạy lại được bằng 1 lệnh).

Các bước:
    1. Đọc data/processed/cars_merged.csv
    2. Tách test 20% bằng GroupShuffleSplit(groups=group_id, random_state=42)
       (PHẢI cùng cách tách với notebook 02 để tập test giống nhau)
    3. Dựng Pipeline [add_features -> build_preprocessor -> mô hình tốt nhất],
       bọc TransformedTargetRegressor(log1p/expm1), set tham số từ results/best_params.json
    4. Fit trên toàn bộ train, đánh giá test ĐÚNG 1 LẦN (MAPE, MAE, RMSE, R²)
    5. Lưu backend/model/best_model.joblib và results/test_metrics.json

Chạy (từ thư mục gốc dự án):
    python -m src.train
"""
from __future__ import annotations

from pathlib import Path

DATA_PATH = Path("data/processed/cars_merged.csv")
PARAMS_PATH = Path("results/best_params.json")
MODEL_PATH = Path("backend/model/best_model.joblib")
METRICS_PATH = Path("results/test_metrics.json")
RANDOM_STATE = 42


def main() -> None:
    """Khi triển khai, đọc tên thuật toán thắng và bộ tham số đã chọn ở notebook 04.

    Dùng đúng tập xe đã giữ lại ở notebook 02 để đối chiếu kết quả cuối.
    Tách price_vnd làm nhãn và group_id làm khóa chia tập trước khi tạo X.
    Đóng gói cả bước tạo đặc trưng và tiền xử lý để API nhận thông số xe thô.
    Nếu học trên log giá, tính sai số sau khi đổi dự đoán về VND.
    Lưu pipeline và bộ metric từ cùng một lần huấn luyện để báo cáo khớp bản demo.
    """
    raise NotImplementedError("TODO: làm sau khi notebook 04 chốt mô hình và best_params.json")


if __name__ == "__main__":
    main()
