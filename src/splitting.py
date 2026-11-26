"""Chia tập đánh giá theo xe sau khi gộp các nguồn tin."""

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from src.preprocessing import GROUP_COL


def split_by_car(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Giữ riêng 20% nhóm xe để đánh giá cuối, kể cả khi một xe có nhiều tin."""
    if GROUP_COL not in df:
        raise ValueError(f"Thiếu cột {GROUP_COL} trong dữ liệu đã gộp.")
    groups = df[GROUP_COL].astype("string").str.strip()
    if groups.isna().any() or groups.eq("").any():
        raise ValueError(f"Mỗi tin cần có {GROUP_COL} trước khi chia tập.")
    if groups.nunique() < 2:
        raise ValueError(f"Cần ít nhất hai {GROUP_COL} khác nhau để chia tập.")
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train, test = next(splitter.split(df, groups=groups))
    return df.iloc[train].copy(), df.iloc[test].copy()
