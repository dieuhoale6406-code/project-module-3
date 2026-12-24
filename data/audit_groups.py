"""Rà soát nhóm tin nghi đăng lại trên train. Chạy python -m data.audit_groups [--out audit.csv]."""
import argparse
from pathlib import Path

import pandas as pd

from data.merge_sources import GROUP_KM_TOL, GROUP_PRICE_TOL, OUT_PATH
from src.splitting import split_by_car

DATA_PATH = Path(__file__).resolve().parents[1] / OUT_PATH
SPECS = ["fuel", "transmission", "seats", "origin", "body_type"]


def audit_groups(train: pd.DataFrame) -> pd.DataFrame:
    """Mỗi nhóm một dòng, mỗi lý do cần kiểm tra một cờ. Giữ nguyên group_id."""
    groups = train.groupby("group_id")
    flags = groups[SPECS].nunique(dropna=True).gt(1).add_prefix("conflict_")
    # Khi ghép bắc cầu, hai tin ở hai đầu có thể cách nhau quá ngưỡng ghép trực tiếp.
    km = groups["km"].agg(["min", "max"])
    price = groups["price_vnd"].agg(["min", "max"])
    flags["chain_km"] = (km["max"] - km["min"] > GROUP_KM_TOL).fillna(False)
    flags["chain_price"] = price["max"] - price["min"] > GROUP_PRICE_TOL * price["max"]
    # Bước gộp không so khớp được tin thiếu km, nên những tin này đứng riêng.
    flags["missing_km"] = groups.size().eq(1) & km["max"].isna()
    return flags


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="CSV chỉ gồm group_id và lý do cần xem lại.")
    args = parser.parse_args(argv)
    train, _ = split_by_car(pd.read_csv(DATA_PATH))
    flags = audit_groups(train)
    review = flags.loc[flags.any(axis=1)]
    conflict = flags.filter(like="conflict_").any(axis=1)
    chain = flags[["chain_km", "chain_price"]].any(axis=1)
    print(f"Nhóm train: {len(flags)} | cần xem lại: {len(review)}")
    print(f"Mâu thuẫn thông số: {conflict.sum()} | vượt ngưỡng bắc cầu: {chain.sum()} "
          f"| tin đơn thiếu km: {flags.missing_km.sum()}")
    if args.out:
        reasons = [",".join(review.columns[row]) for row in review.to_numpy(dtype=bool)]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame({"reasons": reasons}, index=review.index).to_csv(args.out)


if __name__ == "__main__":
    main()
