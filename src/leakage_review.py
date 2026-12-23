"""Rà soát cách chia v2 bằng khóa tin, URL và nhóm. Không chấm nhãn test."""
import pandas as pd

from data.audit_groups import audit_groups
from data.merge_sources import load_raw
from src.baseline import DATA_PATH
from src.evaluate import V2_CV_DIR, V2_DATA, grouped_folds
from src.splitting import split_by_car


def _listing_keys(frame):
    return pd.MultiIndex.from_frame(frame[["source", "listing_id"]].astype("string"))


def _disjoint(left, right):
    if not set(left.url.dropna()).isdisjoint(right.url.dropna()):
        raise ValueError("URL tin rao lặp giữa hai tập.")
    if not set(left.group_id).isdisjoint(right.group_id):
        raise ValueError("Trùng nhóm xe giữa hai tập.")


def _seen(frame, prior):
    matched = _listing_keys(frame).isin(_listing_keys(prior))
    return frame.url.isin(prior.url.dropna()) | matched


def review(frame, prior):
    if frame[["source", "listing_id"]].isna().any().any() or _listing_keys(frame).has_duplicates:
        raise ValueError("Thiếu hoặc trùng khóa tin (source, listing_id).")
    train, test = split_by_car(frame)
    _disjoint(train, test)
    validated = []
    for fit, valid, _ in grouped_folds(train.price_vnd, train.group_id):
        _disjoint(train.iloc[fit], train.iloc[valid])
        validated.extend(valid)
    if sorted(validated) != list(range(len(train))):
        raise ValueError("Mỗi tin train phải có đúng một dự đoán ngoài fold.")

    # Đại diện của nhóm có thể đổi sau mỗi lần gộp, nên so từng khóa tin và URL.
    seen = _seen(frame, prior)
    seen_groups = test.loc[seen.loc[test.index], "group_id"].unique()
    unmatched = test.loc[~test.group_id.isin(seen_groups)]
    flags = audit_groups(train)
    return {
        "n_train": len(train), "n_test": len(test), "n_valid": len(validated),
        "train_groups": train.group_id.nunique(), "test_groups": test.group_id.nunique(),
        "missing_date_train": int(train.posted_at.isna().sum()),
        "seen_train": int(seen.loc[train.index].sum()), "seen_test": int(seen.loc[test.index].sum()),
        "seen_groups_test": len(seen_groups),
        "unmatched_test_rows": len(unmatched), "unmatched_test_groups": unmatched.group_id.nunique(),
        "conflicts": int(flags.filter(like="conflict_").any(axis=1).sum()),
        "chains": int(flags[["chain_km", "chain_price"]].any(axis=1).sum()),
        "unknown_km": int(flags.missing_km.sum()),
    }


def save_review(frame, prior, directory=V2_CV_DIR.parent):
    raw = load_raw(DATA_PATH.parents[1] / "raw")
    counts = review(frame, raw)
    _, test = split_by_car(frame)
    prior_train, prior_test = split_by_car(prior)
    counts.update(in_old_train=int(_seen(test, prior_train).sum()),
                  in_old_test=int(_seen(test, prior_test).sum()))
    report = """# Rà soát rò rỉ dữ liệu v2

Chạy `python -m src.leakage_review` tại thư mục dự án.

| Tập | Số tin | Nhóm xe | Tin có khóa hoặc URL trong dữ liệu thô v1 |
|---|---:|---:|---:|
| Train | {n_train} | {train_groups} | {seen_train} |
| Test để riêng | {n_test} | {test_groups} | {seen_test} |

## Đã kiểm tra

- Khóa (nguồn, mã tin) duy nhất. Không trùng URL hay nhóm xe giữa train và test hoặc hai phía của mỗi fold. Mỗi tin trong {n_valid} tin train tham gia validation đúng một lần.
- Tách bằng `split_by_car` trước khi chạy GroupKFold 5 fold. Mỗi lần fit dùng bản sao pipeline mới. Giá là nhãn. Mã nhóm chỉ phục vụ chia tập. Tiêu đề, URL, nguồn, mã tin và giá xe mới không vào mô hình.
- Có {missing_date_train} tin train thiếu ngày đăng. Tuổi thiếu được điền bằng trung vị của phần học trong từng fold. Random Forest có thêm cờ thiếu tuổi. Không dùng ngày crawl thay ngày đăng.
- Bảng so sánh kiểm tra cùng dữ liệu train, mã fold và các chỉ số tổng hợp. Chưa chấm test v2.

## Rủi ro còn lại

- Có {seen_groups_test} nhóm test chứa ít nhất một tin đã gặp ở v1. Đối chiếu theo hai tập đã gộp của v1, {in_old_train} tin đã ở train và {in_old_test} tin đã ở test. Test v1 từng được chấm thăm dò.
- Nếu để riêng toàn bộ nhóm có tin trùng với v1, còn {unmatched_test_rows} tin test thuộc {unmatched_test_groups} nhóm chưa thấy khóa hoặc URL cũ. Chưa tách lại hoặc chấm điểm. Nên khóa cấu hình trước và báo cáo riêng phần này khi đánh giá cuối. Đổi mã tin và URL vẫn có thể che mất xe đăng lại.
- Quy tắc nhóm có dùng giá rao để nhận diện tin trùng nên cách chia phụ thuộc một phần vào nhãn. Đây là khóa gần đúng. Trên train có {conflicts} nhóm mâu thuẫn thông số, {chains} nhóm nối bắc cầu vượt ngưỡng và {unknown_km} tin đơn thiếu km. Các cờ có thể chồng nhau. Cần đối chiếu trước khi kết luận các xe hoàn toàn độc lập.
- Báo cáo áp dụng cho baseline, các thử nghiệm tuyến tính và Random Forest trên phiên bản này. Khi thay pipeline, chọn đặc trưng hoặc thêm mô hình, cần chạy lại và đảm bảo mọi bước học thống kê chỉ fit trên phần học của từng fold.
""".format(**counts)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "leakage_review.md").write_text(report, encoding="utf-8")
    return counts


if __name__ == "__main__":
    print(save_review(*(pd.read_csv(path, dtype={"listing_id": "string"})
                        for path in (V2_DATA, DATA_PATH))))
