"""Tạo mô hình giả (DummyRegressor) lưu tạm để chạy và kiểm thử Backend/Frontend
trước khi có backend/model/best_model.joblib từ src/train.py.

Chạy (từ thư mục gốc dự án):
    python -m backend.create_dummy_model
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor

DUMMY_MODEL_PATH = Path(__file__).parent / "model" / "dummy_model.joblib"

# Giá mẫu tham khảo (VND) của các dòng xe cũ phổ biến tại Việt Nam (trung vị = 520 triệu)
_SAMPLE_PRICES_VND = np.array(
    [
        320_000_000.0,
        420_000_000.0,
        460_000_000.0,
        520_000_000.0,
        580_000_000.0,
        690_000_000.0,
        850_000_000.0,
    ],
    dtype=float,
)


def build_dummy_model() -> DummyRegressor:
    """Khởi tạo và fit DummyRegressor(strategy='median') trên giá mẫu."""
    X_dummy = pd.DataFrame({"year": [2017, 2018, 2019, 2020, 2021, 2022, 2023]})
    model = DummyRegressor(strategy="median")
    model.fit(X_dummy, _SAMPLE_PRICES_VND)
    return model


def save_dummy_model(path: Path = DUMMY_MODEL_PATH) -> Path:
    """Lưu DummyRegressor ra file joblib."""
    path.parent.mkdir(parents=True, exist_ok=True)
    model = build_dummy_model()
    joblib.dump(model, path)
    return path


if __name__ == "__main__":
    out = save_dummy_model()
    print(f"Đã lưu mô hình giả tại: {out}")
