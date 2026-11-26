"""Tạo đặc trưng mới từ cột gốc. Dùng trong Pipeline qua FunctionTransformer(add_features).

Chỉ được dùng thông tin của CHÍNH dòng đó (không dùng giá, không thống kê trên cả bảng),
để có thể chạy an toàn trước bước chia fold.
"""
from __future__ import annotations

import pandas as pd

LUXURY_BRANDS = {"mercedes-benz", "bmw", "audi", "lexus", "porsche", "land-rover", "volvo"}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Nhận DataFrame thô (cột theo backend/schemas.py), trả về bản sao có thêm:
    car_age, km_per_year, is_luxury, is_imported. Tuổi xe dựa vào năm quan sát
    của tin. Giá niêm yết new_price_vnd có thể ghép từ bảng tra độc lập.
    """
    raise NotImplementedError("TODO: tạo đặc trưng, xem notebooks/03_Feature_Engineering")
