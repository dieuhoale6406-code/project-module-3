"""Generate a dictionary and quality report from a verified merged CSV."""
import argparse
from pathlib import Path

import pandas as pd

from data import merge_sources


# Logical type, business meaning (including units), safe example, role, handling.
COLUMNS = {
    "source": ("Chuỗi", "Nguồn tin", "bonbanh", "Đối chiếu", "Ghép với listing_id làm khóa tin."),
    "listing_id": ("Chuỗi", "Mã tin trong nguồn", "00123", "Định danh", "Giữ số 0 đầu mã."),
    "url": ("Chuỗi", "Liên kết tin", "example.org/xe/123", "Đối chiếu", "Loại khỏi đầu vào mô hình."),
    "title": ("Chuỗi", "Tiêu đề tin", "Toyota Vios 2020", "Kiểm tra", "Dùng để lọc xe ngoài phạm vi, tránh đưa giá trong tiêu đề vào X."),
    "brand": ("Chuỗi", "Hãng xe", "toyota", "Đặc trưng", "Chuẩn hóa tên và bí danh."),
    "model": ("Chuỗi", "Dòng xe", "vios", "Đặc trưng", "Chuẩn hóa tên, bỏ dấu nối khi so khớp."),
    "year": ("Số nguyên", "Năm sản xuất", "2020", "Đặc trưng", "Loại tin thiếu năm hoặc ngoài khoảng 1980 đến năm quan sát."),
    "price_vnd": ("Số", "Giá rao (VND)", "450000000", "Biến đích", "Loại nếu thiếu hoặc ngoài 50 triệu đến 20 tỷ đồng."),
    "km": ("Số", "Quãng đường đã đi (km)", "50000", "Đặc trưng", "Đánh dấu thiếu nếu âm, trên một triệu hoặc bằng 0 khi xe trên một năm tuổi."),
    "fuel": ("Phân loại", "Nhiên liệu", "xăng", "Đặc trưng", "Quy về xăng, dầu, điện, hybrid. Để trống nếu chưa rõ."),
    "transmission": ("Phân loại", "Hộp số", "tự động", "Đặc trưng", "Chuẩn hóa số tay và tự động."),
    "city": ("Chuỗi", "Tỉnh hoặc thành phố", "Hà Nội", "Đặc trưng", "Chuẩn hóa tiền tố và tên viết tắt."),
    "origin": ("Phân loại", "Xuất xứ", "trong nước", "Đặc trưng", "Quy về trong nước hoặc nhập khẩu."),
    "body_type": ("Phân loại", "Kiểu dáng", "sedan", "Đặc trưng", "Chuẩn hóa nhãn. Giữ thiếu nếu chưa rõ."),
    "seats": ("Số nguyên", "Số chỗ ngồi (chỗ)", "5", "Đặc trưng", "Loại xe trên 9 chỗ. Giữ giá trị thiếu."),
    "engine_l": ("Số thực", "Dung tích động cơ (lít)", "1.5", "Đặc trưng", "Không suy từ tên dòng xe."),
    "color": ("Chuỗi", "Màu ngoại thất", "den", "Mô tả", "Chuyển chữ thường, bỏ dấu."),
    "drivetrain": ("Chuỗi", "Hệ dẫn động", "FWD", "Mô tả", "Giữ giá trị nguồn cung cấp."),
    "interior_color": ("Chuỗi", "Màu nội thất", "kem", "Mô tả", "Chuyển chữ thường, bỏ dấu."),
    "doors": ("Số nguyên", "Số cửa (cửa)", "4", "Mô tả", "Chuyển sang số, giữ thiếu."),
    "posted_at": ("Ngày", "Ngày đăng do nguồn công bố", "2026-12-09", "Thời điểm", "Giờ Việt Nam. Bỏ trống nếu thiếu, sai ngày, trước năm sản xuất hoặc sau ngày thu thập."),
    "crawled_at": ("Ngày", "Ngày thu thập", "2026-12-09", "Thời điểm", "Dùng năm quan sát để tính tuổi xe."),
    "new_price_vnd": ("Số", "Giá xe mới (VND)", "Trống", "Dự phòng", "V1 không dùng bảng giá mới. Loại khỏi X."),
    "new_price_level": ("Phân loại", "Cấp ghép giá mới", "none", "Dự phòng", "V1 dùng none. Loại khỏi X."),
    "group_id": ("Chuỗi", "Nhóm tin nghi cùng xe", "bonbanh:00123", "Chia nhóm", "Chỉ dùng khi chia tập và fold, loại khỏi X."),
}
REASONS = {
    "missing_price": "Thiếu giá",
    "missing_year": "Thiếu năm hoặc năm ngoài phạm vi",
    "new_vehicle": "Xe đời năm quan sát và 0 km",
    "price_out_of_range": "Giá ngoài 50 triệu đến 20 tỷ đồng",
    "truck_or_bus": "Xe tải, xe khách hoặc trên 9 chỗ",
}


def table(headers, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(headers), line(["---"] * len(headers)), *(line(row) for row in rows)])


def missing(series):
    return f"{series.isna().mean():.2%}".replace(".", ",")


def version(df):
    return "v2" if "posted_at" in df else "v1"


def data_dictionary(df):
    unknown = set(df.columns) - COLUMNS.keys()
    if unknown:
        raise ValueError(f"Chưa mô tả cột {sorted(unknown)}")
    rows = []
    for col in df:
        sources = sorted(df.loc[df[col].notna(), "source"].unique())
        coverage = ", ".join(sources) or "Không có"
        if col in {"new_price_level", "group_id"}:
            coverage = "Tạo khi gộp"
        *description, rule = COLUMNS[col]
        if version(df) == "v2":
            rule = rule.replace("V1", "V2")
            if col == "crawled_at":
                rule = "Kiểm tra thời điểm thu thập. Không điền thay ngày đăng."
        rows.append([f"`{col}`", *description, rule, missing(df[col]), coverage])
    headers = ["Cột", "Kiểu", "Ý nghĩa", "Ví dụ", "Vai trò", "Quy tắc", "Thiếu", "Nguồn có giá trị"]
    return (
        f"# Data dictionary · Ô tô cũ Việt Nam\n\n"
        f"Mỗi dòng là một tin rao. [CSV {version(df)}](processed/cars_merged.csv) có {len(df)} tin và {len(df.columns)} cột. "
        "Các ví dụ nhằm giải thích định dạng. Kiểu dữ liệu mô tả ý nghĩa của cột trong nghiệp vụ.\n\n"
        + table(headers, rows)
        + "\n\nTỷ lệ thiếu tính trên tất cả tin sau làm sạch. Một nguồn được liệt kê khi có ít nhất một giá trị. "
        "Xem [báo cáo chất lượng](data_quality_report.md) để đối chiếu theo nguồn.\n"
    )


def _percentiles(values):
    if not values.notna().any():
        return "—"
    return " / ".join(f"{value:.0f}" for value in values.quantile([0.1, 0.5, 0.9]))


def _source_coverage(df):
    coverage, distributions = [], []
    for source, rows in [*df.groupby("source", sort=True), ("**Tổng**", df)]:
        models = rows[["brand", "model"]].dropna().copy()
        models["model"] = models.model.map(merge_sources.model_key)
        published = rows.posted_at.count()
        rate = f"{published / len(rows):.2%}".replace(".", ",")
        coverage.append([source, len(rows), rows.group_id.nunique(), rows.brand.nunique(),
                         len(models.dropna().drop_duplicates()), published, rate])
        distributions.append([source, _percentiles(rows.year),
                              _percentiles(rows.price_vnd / 1e6), _percentiles(rows.km)])
    return [
        "## Độ phủ sau lọc và loại trùng",
        table(["Nguồn", "Tin", "Nhóm xe", "Hãng", "Cặp hãng–dòng", "Có ngày đăng", "Độ phủ"], coverage),
        "Tổng đếm lại trên toàn bộ dữ liệu vì nhiều nguồn có thể cùng một nhóm xe, hãng hoặc dòng. "
        "Độ phủ là tỷ lệ tin có ngày đăng hợp lệ trong từng nguồn.",
        "Các mốc P10 / P50 / P90 dưới đây chỉ dùng để kiểm tra phạm vi mẫu. "
        "Tính trên giá trị có dữ liệu và làm tròn đến số nguyên. Dấu — chỉ cột thiếu hoàn toàn.",
        table(["Nguồn", "Năm sản xuất", "Giá rao (triệu VND)", "Số km"], distributions),
    ]


def quality_report(df, log, reasons):
    steps = dict(log)
    loaded, filtered, unique = (steps[key] for key in ("load", "filter", "dedupe"))
    sources = sorted(set(loaded) - {"total"})
    kept = df["source"].value_counts().to_dict()
    if sum(reasons.values()) != loaded["total"] - filtered["total"] or set(reasons) - REASONS.keys():
        raise ValueError("Số tin loại theo lý do không khớp bước lọc.")
    if kept != {k: v for k, v in unique.items() if k != "total" and v} or len(df) != unique["total"]:
        raise ValueError("Số tin theo nguồn không khớp sau bước loại trùng.")

    counts = []
    for key in sources + ["total"]:
        n, f, k = loaded.get(key, 0), filtered.get(key, 0), unique.get(key, 0)
        counts.append(["**Tổng**" if key == "total" else key, n, n - f, f - k, k])
    groups = df.groupby("source", sort=True)
    rates = [
        [f"`{col}`", missing(df[col]), *(missing(frame[col]) for _, frame in groups)]
        for col in df
    ]
    group_sizes = df["group_id"].value_counts()
    sample_note = (
        "Carpla lọc URL có năm 2005–2024. Năm sản xuất ở trang chi tiết có thể khác."
        if "posted_at" in df else "Crawler Carpla chỉ lấy xe đến đời 2024."
    )
    sections = [
        "# Chất lượng dữ liệu · Ô tô cũ Việt Nam",
        f"## Từ tin thô đến dữ liệu {version(df)}",
        table(["Nguồn", "Tin thô", "Loại khi lọc", "Loại trùng", "Giữ lại"], counts),
        "Mỗi tin bị lọc được tính một lần theo lý do đầu tiên trong mã gộp. "
        "Bước loại trùng tiếp theo chỉ xét cặp `source` và `listing_id`.",
        table(["Lý do lọc", "Số tin"], [[label, reasons.get(key, 0)] for key, label in REASONS.items()]),
        "## Các tin nghi cùng xe",
        f"{len(df)} tin thuộc {len(group_sizes)} nhóm. Có {(group_sizes > 1).sum()} nhóm từ hai tin trở lên. "
        f"Chênh lệch {len(df) - len(group_sizes)} tin so với số nhóm vẫn được giữ trong CSV.",
        "Nhóm dựa trên hãng, dòng, năm, số km chênh tối đa 1.000 và giá chênh tối đa 5% theo từng cặp. "
        "Các cặp có thể nối bắc cầu. Đây là ước lượng, có thể gộp nhầm hoặc bỏ sót tin đăng lại. "
        "Luôn giữ mỗi nhóm ở cùng một phía khi chia train/test hoặc chia fold.",
        "## Tỷ lệ thiếu sau khi làm sạch",
        "Mỗi cột phần trăm dùng số tin giữ lại của chính nguồn đó làm mẫu số. "
        "Một tin có thể thiếu nhiều thuộc tính và vẫn được giữ. "
        "Xem [data dictionary](data_dictionary.md) để tra quy tắc cho từng trường.",
        table(["Trường", "Toàn bộ", *sorted(kept)], rates),
        *(_source_coverage(df) if {"posted_at", "year", "price_vnd", "km", "brand", "model"} <= set(df) else []),
        "## Giới hạn sử dụng",
        f"Giá rao có thể khác giá giao dịch. {sample_note} "
        f"Độ phủ thuộc tính khác nhau theo nguồn. {version(df).upper()} chưa ghép bảng giá mới. "
        "Các thống kê này phục vụ kiểm tra dữ liệu. Chỉ dùng tập train để phân tích và chọn mô hình.",
    ]
    return "\n\n".join(sections) + "\n"


def generate(data_dir: Path):
    raw = data_dir / "raw"
    df = pd.read_csv(data_dir / "processed/cars_merged.csv", dtype={"listing_id": "string"})
    log = []
    expected = merge_sources.build_merged(raw, log=log)
    try:
        pd.testing.assert_frame_equal(df, expected, check_dtype=False)
    except AssertionError as error:
        raise ValueError("cars_merged.csv đã cũ. Chạy lại python -m data.merge_sources.") from error
    normalized = merge_sources.normalize_values(merge_sources.load_raw(raw))
    reasons = merge_sources.invalid_reasons(normalized).value_counts().to_dict()
    dictionary = data_dictionary(df)
    report = quality_report(df, log, reasons)
    (data_dir / "data_dictionary.md").write_text(dictionary, encoding="utf-8")
    (data_dir / "data_quality_report.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    generate(parser.parse_args().data_dir)
