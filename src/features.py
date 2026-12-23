"""Tạo đặc trưng mới từ cột gốc. Dùng trong Pipeline qua FunctionTransformer(add_features).

Chỉ được dùng thông tin của CHÍNH dòng đó (không dùng giá, không thống kê trên cả bảng),
để có thể chạy an toàn trước bước chia fold.
"""
from __future__ import annotations

import pandas as pd

LUXURY_BRANDS = {"mercedes-benz", "bmw", "audi", "lexus", "porsche", "land-rover", "volvo"}


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Ba biến thăm dò của notebook, giữ quy tắc cũ để đối chiếu CSV v1."""
    df = df.copy()
    km = pd.to_numeric(df['km'], errors='coerce')
    df['km_category'] = pd.Series(pd.NA, index=df.index, dtype='string')
    df.loc[km < 20_000, 'km_category'] = 'very low'
    df.loc[(km >= 20_000) & (km < 50_000), 'km_category'] = 'low'
    df.loc[(km >= 50_000) & (km < 100_000), 'km_category'] = 'medium'
    df.loc[(km >= 100_000) & (km <= 150_000), 'km_category'] = 'high'
    df.loc[km > 150_000, 'km_category'] = 'very high'

    engine_l = pd.to_numeric(df['engine_l'], errors='coerce')
    df['engine_category'] = pd.Series(pd.NA, index=df.index, dtype='string')
    df.loc[engine_l < 1.0, 'engine_category'] = 'small'
    df.loc[(engine_l >= 1.0) & (engine_l < 1.5), 'engine_category'] = 'compact'
    df.loc[(engine_l >= 1.5) & (engine_l < 2.0), 'engine_category'] = 'medium'
    df.loc[(engine_l >= 2.0) & (engine_l <= 3.0), 'engine_category'] = 'large'
    df.loc[engine_l > 3.0, 'engine_category'] = 'very large'

    # Bản v1 gán cả xuất xứ thiếu vào 0. Cần rà lại khi chọn biến.
    origin_normalized = df['origin'].astype('string').str.strip().str.casefold()
    df['is_imported'] = origin_normalized.eq('nhập khẩu').fillna(False).astype('int8')
    return df
