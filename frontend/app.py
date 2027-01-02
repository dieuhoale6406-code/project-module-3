"""Streamlit UI: Định giá ô tô cũ (3 tab: Định giá xe, Thị trường, Mô hình).

- Tab 1 (Định giá xe): Form nhập xe đồng bộ miền hợp lệ với Backend -> gọi POST /predict
  -> hiển thị giá, khoảng giá tham khảo, cảnh báo dummy model và biểu đồ SHAP cục bộ.
- Tab 2 (Thị trường): Đọc data/processed/cars_merged.csv (cache với st.cache_data),
  bộ lọc hãng/năm/tỉnh và 4 biểu đồ EDA (tuổi xe tính theo năm crawl).
- Tab 3 (Mô hình): Đọc kết quả thực tế từ results/cv/*.csv (mape_mean, mae_mean, rmse_mean, r2_mean),
  results/linear_experiment.csv, results/before_after.csv, results/test_metrics.json
  và giữ chỗ phần SHAP toàn cục để tích hợp sau.

Chạy:  streamlit run frontend/app.py   (Backend chạy trước ở cổng 8000)
"""
from __future__ import annotations

from datetime import date
import json
import os
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MERGED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cars_merged.csv"
RESULTS_DIR = PROJECT_ROOT / "results"
CV_DIR = RESULTS_DIR / "cv"
LINEAR_EXP_PATH = RESULTS_DIR / "linear_experiment.csv"
TEST_METRICS_PATH = RESULTS_DIR / "test_metrics.json"
BEFORE_AFTER_PATH = RESULTS_DIR / "before_after.csv"

FB_FONT = '-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif'

FEATURE_LABELS = {
    "brand": "brand (Hãng)",
    "model": "model (Dòng xe)",
    "year": "year (Năm SX)",
    "car_age": "car_age (Tuổi xe)",
    "km": "km (Số km)",
    "km_per_year": "km_per_year",
    "origin": "origin (Xuất xứ)",
    "transmission": "transmission (Hộp số)",
    "fuel": "fuel (Nhiên liệu)",
    "engine_l": "engine_l (Dung tích)",
    "seats": "seats (Số chỗ)",
    "city": "city (Tỉnh/thành)",
    "body_type": "body_type (Kiểu dáng)",
}

FIELD_LABELS_VI = {
    "brand": "Hãng xe",
    "model": "Dòng xe",
    "year": "Năm sản xuất",
    "km": "Số km đã đi",
    "origin": "Xuất xứ",
    "transmission": "Hộp số",
    "fuel": "Nhiên liệu",
    "engine_l": "Dung tích (L)",
    "seats": "Số chỗ",
    "city": "Tỉnh/thành",
    "body_type": "Kiểu dáng",
}

BASE_CSS = f"""
<style>
    html, body, .stApp, .stMarkdown, .stMetric, .stTabs,
    input, textarea, select, button, label {{
        font-family: {FB_FONT} !important;
    }}
    .block-container, [data-testid="stMainBlockContainer"] {{
        padding-top: 2.5rem;
        max-width: 1120px;
    }}
    .app-subtitle {{
        opacity: 0.72;
        font-size: 0.95rem;
        margin-top: -0.5rem;
        margin-bottom: 1rem;
    }}
</style>
"""


def is_dark_theme() -> bool:
    """Đọc chế độ Sáng/Tối hiện tại từ theme gốc của Streamlit."""
    try:
        return getattr(st.context.theme, "type", "light") == "dark"
    except Exception:
        return False


def style_altair_chart(chart: alt.Chart, dark_mode: bool) -> alt.Chart:
    """Áp dụng font Facebook và màu trục chữ phù hợp nền Sáng/Tối cho biểu đồ Altair."""
    label_color = "#e4e6eb" if dark_mode else "#1c1e21"
    grid_color = "#3e4042" if dark_mode else "#e4e6eb"
    return (
        chart.configure(font=FB_FONT, background="transparent")
        .configure_axis(
            labelColor=label_color,
            titleColor=label_color,
            domainColor=grid_color,
            tickColor=grid_color,
            gridColor=grid_color,
        )
        .configure_view(strokeWidth=0)
    )


def format_millions(vnd: float) -> str:
    """Đổi giá VND sang chuỗi triệu đồng dễ đọc."""
    return f"{vnd / 1e6:,.0f} triệu VND"


def format_interval_line(confidence: dict) -> str:
    """Tạo dòng khoảng giá tham khảo theo nguồn sai số."""
    low_m = float(confidence["low"]) / 1e6
    high_m = float(confidence["high"]) / 1e6
    method = confidence.get("method")
    margin_pct = confidence.get("margin_pct")
    if method == "quantile":
        detail = "theo quantile model"
    elif isinstance(margin_pct, (int, float)):
        pct = margin_pct * 100
        if method in ("demo_default", "default_mape"):
            detail = f"theo biên độ demo mặc định ±{pct:.1f}%"
        elif method == "test_mape":
            detail = f"theo sai số ±{pct:.1f}% trên tập test"
        else:
            detail = f"theo sai số ±{pct:.1f}% GroupKFold CV"
    else:
        detail = "theo sai số đánh giá"
    return f"Khoảng tham khảo: **{low_m:,.0f} – {high_m:,.0f} triệu** ({detail})"


def format_api_error(response: requests.Response) -> str:
    """Chuyển lỗi HTTP (đặc biệt 422 Pydantic validation) sang thông báo tiếng Việt thân thiện."""
    status = response.status_code
    try:
        payload = response.json()
    except ValueError:
        return f"Yêu cầu không thành công (mã lỗi {status}). Vui lòng kiểm tra lại thông tin đã nhập."

    detail = payload.get("detail") if isinstance(payload, dict) else None
    if status == 422 and isinstance(detail, list):
        messages: list[str] = []
        for err in detail:
            if not isinstance(err, dict):
                continue
            loc = err.get("loc") or []
            field_key = str(loc[-1]) if loc else ""
            field_label = FIELD_LABELS_VI.get(field_key, field_key or "Trường dữ liệu")
            err_type = str(err.get("type", ""))
            msg = str(err.get("msg", "")).removeprefix("Value error, ")
            ctx = err.get("ctx") or {}

            if err_type == "string_too_short":
                reason = "không được để trống"
            elif err_type == "greater_than_equal":
                reason = f"phải từ {ctx.get('ge')} trở lên"
            elif err_type == "less_than_equal":
                reason = f"không được vượt quá {ctx.get('le')}"
            elif "parsing" in err_type:
                reason = "phải là giá trị số hợp lệ"
            else:
                reason = msg or "giá trị không hợp lệ"
            messages.append(f"**{field_label}**: {reason}")
        if messages:
            return "Thông tin xe chưa hợp lệ — " + "; ".join(messages) + "."
        return "Thông tin xe nhập vào chưa hợp lệ. Vui lòng kiểm tra lại các trường."

    if isinstance(detail, str) and detail.strip():
        return detail.strip()
    return f"Không thể xử lý dự đoán (mã lỗi {status}). Vui lòng kiểm tra lại dữ liệu."


def compute_age_median_table(df: pd.DataFrame) -> pd.DataFrame:
    """Tính giá trung vị (triệu VND) theo tuổi xe tại năm thu thập (crawled_at)."""
    if not {"year", "price_vnd"}.issubset(df.columns):
        return pd.DataFrame(columns=["car_age", "price_m"])
    cols = ["year", "price_vnd"] + (["crawled_at"] if "crawled_at" in df.columns else [])
    age_df = df[cols].copy()
    age_df["year"] = pd.to_numeric(age_df["year"], errors="coerce")
    age_df["price_m"] = pd.to_numeric(age_df["price_vnd"], errors="coerce") / 1e6
    if "crawled_at" in age_df.columns:
        crawl_years = pd.to_datetime(age_df["crawled_at"], format="mixed", errors="coerce").dt.year
        age_df["crawl_year"] = crawl_years.fillna(date.today().year)
    else:
        age_df["crawl_year"] = date.today().year

    age_df = age_df.dropna(subset=["year", "price_m", "crawl_year"])
    if age_df.empty:
        return pd.DataFrame(columns=["car_age", "price_m"])
    age_df["car_age"] = age_df["crawl_year"].astype(int) - age_df["year"].astype(int)
    age_df = age_df[age_df["car_age"] >= 0]
    if age_df.empty:
        return pd.DataFrame(columns=["car_age", "price_m"])
    return age_df.groupby("car_age", as_index=False)["price_m"].median()


def format_cv_summary_table(df: pd.DataFrame) -> pd.DataFrame:
    """Định dạng bảng kết quả GroupKFold CV (mape_mean, mae_mean, rmse_mean, r2_mean) dễ đọc."""
    out = pd.DataFrame()
    if "name" in df.columns:
        out["Mô hình"] = df["name"]
    if "mape_mean" in df.columns:
        if "mape_std" in df.columns:
            out["MAPE (%)"] = df.apply(
                lambda r: f"{r['mape_mean']:.2f} ± {r['mape_std']:.2f}", axis=1
            )
        else:
            out["MAPE (%)"] = df["mape_mean"].map(lambda v: f"{v:.2f}")
    if "mae_mean" in df.columns:
        out["MAE (triệu VND)"] = (df["mae_mean"] / 1e6).map(lambda v: f"{v:,.1f}")
    if "rmse_mean" in df.columns:
        out["RMSE (triệu VND)"] = (df["rmse_mean"] / 1e6).map(lambda v: f"{v:,.1f}")
    if "r2_mean" in df.columns:
        out["R²"] = df["r2_mean"].map(lambda v: f"{v:.4f}")
    if "negative_count" in df.columns:
        out["Số dự đoán âm"] = df["negative_count"].astype(int)
    return out if not out.empty else df


@st.cache_data(show_spinner=False)
def load_csv_cached(path_str: str) -> pd.DataFrame | None:
    """Đọc file CSV một lần và lưu đệm bằng st.cache_data."""
    path = Path(path_str)
    if not path.exists():
        return None
    return pd.read_csv(path)


@st.cache_data(show_spinner=False)
def load_cv_directory_cached(cv_dir_str: str) -> pd.DataFrame | None:
    """Gộp tất cả các file kết quả mô hình trong results/cv/*.csv và sắp xếp theo mape_mean."""
    cv_dir = Path(cv_dir_str)
    if not cv_dir.is_dir():
        return None
    frames: list[pd.DataFrame] = []
    for csv_file in sorted(cv_dir.glob("*.csv")):
        try:
            part = pd.read_csv(csv_file)
            if not part.empty:
                if "name" not in part.columns:
                    part.insert(0, "name", csv_file.stem)
                frames.append(part)
        except (OSError, ValueError):
            continue
    if not frames:
        return None
    merged = pd.concat(frames, ignore_index=True)
    if "mape_mean" in merged.columns:
        merged = merged.sort_values("mape_mean", ascending=True, ignore_index=True)
    return merged


@st.cache_data(show_spinner=False)
def load_json_cached(path_str: str) -> dict | None:
    """Đọc file JSON một lần và lưu đệm bằng st.cache_data."""
    path = Path(path_str)
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_data(show_spinner=False)
def find_global_shap_images(results_dir_str: str) -> list[str]:
    """Tìm các hình SHAP toàn cục đã lưu trong thư mục results/."""
    results_dir = Path(results_dir_str)
    if not results_dir.exists():
        return []
    preferred = [
        results_dir / "shap_summary.png",
        results_dir / "shap_global.png",
        results_dir / "shap_beeswarm.png",
        results_dir / "shap_bar.png",
    ]
    found: list[Path] = [p for p in preferred if p.exists()]
    for pattern in ("*shap*.png", "*shap*.jpg", "*shap*.jpeg"):
        for p in sorted(results_dir.glob(pattern)):
            if p not in found:
                found.append(p)
    return [str(p) for p in found]


def render_shap_chart(contributions: list[dict], dark_mode: bool = False) -> None:
    """Vẽ biểu đồ cột ngang SHAP đối xứng quanh trục 0 (xanh = tăng giá, xám = giảm giá)."""
    df = pd.DataFrame(contributions[:5])
    if df.empty or not {"feature", "contribution"}.issubset(df.columns):
        return
    df = df.copy()
    df["label"] = df["feature"].map(lambda name: FEATURE_LABELS.get(str(name), str(name)))
    df["abs_val"] = df["contribution"].abs()
    df["direction"] = df["contribution"].apply(lambda v: "Tăng giá" if v >= 0 else "Giảm giá")
    df = df.sort_values("abs_val", ascending=False)

    pos_color = "#1877f2"
    neg_color = "#737373" if dark_mode else "#9ca3af"
    rule_color = "#404040" if dark_mode else "#d1d5db"

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("contribution:Q", title=None, axis=alt.Axis(grid=False)),
            y=alt.Y("label:N", sort=df["label"].tolist(), title=None),
            color=alt.Color(
                "direction:N",
                legend=None,
                scale=alt.Scale(domain=["Tăng giá", "Giảm giá"], range=[pos_color, neg_color]),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Đặc trưng"),
                alt.Tooltip("contribution:Q", title="Đóng góp (SHAP)", format="+.4f"),
                alt.Tooltip("direction:N", title="Ảnh hưởng"),
            ],
        )
    )
    zero_rule = (
        alt.Chart(pd.DataFrame({"x": [0]}))
        .mark_rule(color=rule_color, strokeWidth=1.5)
        .encode(x="x:Q")
    )
    chart = style_altair_chart((bars + zero_rule).properties(height=max(190, len(df) * 40)), dark_mode)
    st.altair_chart(chart, width="stretch")


def fetch_health() -> tuple[dict | None, str | None]:
    """Kiểm tra trạng thái Backend /health."""
    try:
        response = requests.get(f"{API_URL}/health", timeout=3)
        response.raise_for_status()
        data = response.json()
        if "status" not in data or "model_loaded" not in data:
            return None, "Backend trả về trạng thái không hợp lệ."
        return data, None
    except requests.RequestException:
        return None, f"Không kết nối được Backend tại {API_URL}"
    except (ValueError, TypeError):
        return None, "Backend trả về trạng thái không hợp lệ."


def render_market_tab(dark_mode: bool = False) -> None:
    """Tab 2 — Thị trường: bộ lọc hãng/năm/tỉnh và 4 biểu đồ EDA từ cars_merged.csv."""
    bar_color = "#1877f2"
    df = load_csv_cached(str(MERGED_DATA_PATH))
    if df is None or df.empty:
        st.info(
            "Chưa có file `data/processed/cars_merged.csv`. "
            "Sau khi nhóm gộp dữ liệu, bộ lọc và 4 biểu đồ thị trường sẽ tự hiển thị tại đây."
        )
        sources = pd.DataFrame(
            [
                {"Nguồn dữ liệu": "Bonbanh", "URL": "bonbanh.com"},
                {"Nguồn dữ liệu": "Oto.com.vn", "URL": "oto.com.vn"},
                {"Nguồn dữ liệu": "Carpla", "URL": "carpla.vn"},
                {"Nguồn dữ liệu": "Muaban", "URL": "muaban.net"},
            ]
        )
        st.dataframe(sources, hide_index=True, width="stretch")
        return

    filtered = df.copy()
    f1, f2, f3 = st.columns(3)

    if "brand" in filtered.columns:
        brands = sorted(filtered["brand"].dropna().astype(str).unique().tolist())
        selected_brands = f1.multiselect("Lọc theo hãng", brands, placeholder="Tất cả hãng")
        if selected_brands:
            filtered = filtered[filtered["brand"].astype(str).isin(selected_brands)]

    if "year" in filtered.columns:
        years = pd.to_numeric(filtered["year"], errors="coerce").dropna()
        if not years.empty:
            min_y, max_y = int(years.min()), int(years.max())
            if min_y < max_y:
                y_range = f2.slider("Lọc theo năm sản xuất", min_y, max_y, (min_y, max_y))
                filtered = filtered[
                    pd.to_numeric(filtered["year"], errors="coerce").between(y_range[0], y_range[1])
                ]

    if "city" in filtered.columns:
        cities = sorted(filtered["city"].dropna().astype(str).unique().tolist())
        selected_cities = f3.multiselect("Lọc theo tỉnh/thành", cities, placeholder="Tất cả tỉnh/thành")
        if selected_cities:
            filtered = filtered[filtered["city"].astype(str).isin(selected_cities)]

    if filtered.empty:
        st.info("Không có xe nào khớp bộ lọc đã chọn.")
        return

    k1, k2, k3 = st.columns(3)
    k1.metric("Số tin hiển thị", f"{len(filtered):,}")
    if "brand" in filtered.columns:
        k2.metric("Số hãng xe", f"{filtered['brand'].nunique():,}")
    if "price_vnd" in filtered.columns:
        valid_prices = pd.to_numeric(filtered["price_vnd"], errors="coerce").dropna()
        if not valid_prices.empty:
            k3.metric("Giá trung vị", format_millions(float(valid_prices.median())))

    r1c1, r1c2 = st.columns(2, gap="large")
    r2c1, r2c2 = st.columns(2, gap="large")

    # 1. Giá theo tuổi xe (tính theo năm crawl)
    with r1c1:
        st.markdown("##### 1. Giá trung vị theo tuổi xe (tại năm thu thập)")
        by_age = compute_age_median_table(filtered)
        if not by_age.empty:
            c_age = style_altair_chart(
                alt.Chart(by_age)
                .mark_line(point=True, color=bar_color)
                .encode(
                    x=alt.X("car_age:Q", title="Tuổi xe tại thời điểm thu thập (năm)"),
                    y=alt.Y("price_m:Q", title="Giá trung vị (triệu VND)"),
                    tooltip=[
                        alt.Tooltip("car_age:Q", title="Tuổi xe"),
                        alt.Tooltip("price_m:Q", title="Giá trung vị (triệu)", format=",.0f"),
                    ],
                )
                .properties(height=260),
                dark_mode,
            )
            st.altair_chart(c_age, width="stretch")

    # 2. Giá trung vị theo hãng
    with r1c2:
        st.markdown("##### 2. Giá trung vị theo hãng (Top 10 phổ biến)")
        if {"brand", "price_vnd"}.issubset(filtered.columns):
            brand_df = filtered[["brand", "price_vnd"]].copy()
            brand_df["price_m"] = pd.to_numeric(brand_df["price_vnd"], errors="coerce") / 1e6
            brand_df = brand_df.dropna()
            if not brand_df.empty:
                top_brands = (
                    brand_df.groupby("brand", as_index=False)
                    .agg(so_tin=("price_m", "count"), gia_trung_vi=("price_m", "median"))
                    .sort_values("so_tin", ascending=False)
                    .head(10)
                )
                c_brand = style_altair_chart(
                    alt.Chart(top_brands)
                    .mark_bar(color=bar_color, cornerRadiusEnd=3)
                    .encode(
                        x=alt.X("gia_trung_vi:Q", title="Giá trung vị (triệu VND)"),
                        y=alt.Y("brand:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("brand:N", title="Hãng"),
                            alt.Tooltip("gia_trung_vi:Q", title="Giá trung vị (triệu)", format=",.0f"),
                            alt.Tooltip("so_tin:Q", title="Số tin"),
                        ],
                    )
                    .properties(height=260),
                    dark_mode,
                )
                st.altair_chart(c_brand, width="stretch")

    # 3. Số tin theo tỉnh/thành
    with r2c1:
        st.markdown("##### 3. Số tin theo tỉnh/thành (Top 10)")
        if "city" in filtered.columns:
            city_counts = (
                filtered["city"]
                .dropna()
                .astype(str)
                .value_counts()
                .head(10)
                .rename_axis("city")
                .reset_index(name="so_tin")
            )
            if not city_counts.empty:
                c_city = style_altair_chart(
                    alt.Chart(city_counts)
                    .mark_bar(color=bar_color, cornerRadiusEnd=3)
                    .encode(
                        x=alt.X("so_tin:Q", title="Số lượng tin"),
                        y=alt.Y("city:N", sort="-x", title=None),
                        tooltip=[
                            alt.Tooltip("city:N", title="Tỉnh/thành"),
                            alt.Tooltip("so_tin:Q", title="Số tin"),
                        ],
                    )
                    .properties(height=260),
                    dark_mode,
                )
                st.altair_chart(c_city, width="stretch")

    # 4. Phân phối log(giá)
    with r2c2:
        st.markdown("##### 4. Phân phối log(giá)")
        if "price_vnd" in filtered.columns:
            prices = pd.to_numeric(filtered["price_vnd"], errors="coerce").dropna()
            prices = prices[prices > 0]
            if not prices.empty:
                log_df = pd.DataFrame({"log_price": np.log1p(prices)})
                c_log = style_altair_chart(
                    alt.Chart(log_df)
                    .mark_bar(color=bar_color, cornerRadiusEnd=2)
                    .encode(
                        x=alt.X("log_price:Q", bin=alt.Bin(maxbins=25), title="log(giá VND)"),
                        y=alt.Y("count():Q", title="Số lượng tin"),
                        tooltip=[alt.Tooltip("count():Q", title="Số lượng tin")],
                    )
                    .properties(height=260),
                    dark_mode,
                )
                st.altair_chart(c_log, width="stretch")


def render_model_tab(health: dict | None, dark_mode: bool = False) -> None:
    """Tab 3 — Mô hình: đọc kết quả thực tế từ results/cv/*.csv, linear_experiment.csv,
    test_metrics.json, before_after.csv và giữ phần SHAP toàn cục để tích hợp sau."""
    bar_color = "#1877f2"

    metrics = load_json_cached(str(TEST_METRICS_PATH))
    if metrics:
        st.markdown("#### Kết quả đánh giá trên tập test cuối (`results/test_metrics.json`)")
        cols = st.columns(min(4, max(1, len(metrics))))
        for col, (key, val) in zip(cols, list(metrics.items())[:4]):
            formatted = f"{val:,.4f}" if isinstance(val, float) else str(val)
            col.metric(key.upper(), formatted)

    st.markdown("#### So sánh các mô hình trên 5-fold GroupKFold (`results/cv/*.csv`)")
    cv_df = load_cv_directory_cached(str(CV_DIR))
    if cv_df is not None and not cv_df.empty:
        c_table, c_chart = st.columns([1.3, 1.0], gap="large")
        with c_table:
            st.dataframe(format_cv_summary_table(cv_df), hide_index=True, width="stretch")
        with c_chart:
            if {"name", "mape_mean"}.issubset(cv_df.columns):
                chart_cv = style_altair_chart(
                    alt.Chart(cv_df)
                    .mark_bar(color=bar_color, cornerRadiusEnd=3)
                    .encode(
                        x=alt.X("mape_mean:Q", title="MAPE trung bình (%)"),
                        y=alt.Y("name:N", sort="x", title=None),
                        tooltip=[
                            alt.Tooltip("name:N", title="Mô hình"),
                            alt.Tooltip("mape_mean:Q", title="MAPE (%)", format=".2f"),
                        ],
                    )
                    .properties(height=max(160, len(cv_df) * 44)),
                    dark_mode,
                )
                st.altair_chart(chart_cv, width="stretch")
    else:
        st.info("Chưa có kết quả đánh giá trong `results/cv/`.")

    lin_df = load_csv_cached(str(LINEAR_EXP_PATH))
    if lin_df is not None and not lin_df.empty:
        st.markdown("#### Thử nghiệm đặc trưng & biến đổi log(giá) (`results/linear_experiment.csv`)")
        c_ltable, c_lchart = st.columns([1.3, 1.0], gap="large")
        with c_ltable:
            st.dataframe(format_cv_summary_table(lin_df), hide_index=True, width="stretch")
        with c_lchart:
            if {"name", "mape_mean"}.issubset(lin_df.columns):
                chart_lin = style_altair_chart(
                    alt.Chart(lin_df)
                    .mark_bar(color=bar_color, cornerRadiusEnd=3)
                    .encode(
                        x=alt.X("mape_mean:Q", title="MAPE trung bình (%)"),
                        y=alt.Y("name:N", sort="x", title=None),
                        tooltip=[
                            alt.Tooltip("name:N", title="Cấu hình"),
                            alt.Tooltip("mape_mean:Q", title="MAPE (%)", format=".2f"),
                        ],
                    )
                    .properties(height=max(180, len(lin_df) * 42)),
                    dark_mode,
                )
                st.altair_chart(chart_lin, width="stretch")

    ba_df = load_csv_cached(str(BEFORE_AFTER_PATH))
    if ba_df is not None and not ba_df.empty:
        st.markdown("#### Trước & sau tinh chỉnh tham số (`results/before_after.csv`)")
        st.dataframe(ba_df, hide_index=True, width="stretch")

    st.markdown("#### Giải thích mô hình toàn cục (SHAP)")
    shap_images = find_global_shap_images(str(RESULTS_DIR))
    if shap_images:
        for img_path in shap_images:
            st.image(img_path, caption=Path(img_path).name, width="stretch")
    else:
        st.info(
            "Phần biểu đồ SHAP toàn cục đang được giữ chỗ để tích hợp sau khi hoàn thiện "
            "`notebooks/05_Explainability.ipynb` và `src/explain.py`."
        )

    if health:
        source_note = health.get("model_source") or ("loaded" if health.get("model_loaded") else "none")
        st.caption(
            f"Trạng thái Backend: {health['status']} · model_loaded = {health['model_loaded']} · model_source = {source_note}"
        )


st.set_page_config(page_title="Định giá ô tô cũ", page_icon="🚗", layout="wide")
st.markdown(BASE_CSS, unsafe_allow_html=True)

dark_mode = is_dark_theme()
current_year = date.today().year
health, health_err = fetch_health()
model_ready = bool(health and health.get("model_loaded"))
using_dummy_model = bool(
    health and (health.get("is_dummy") is True or health.get("model_source") == "dummy_model")
)

st.title("Định giá ô tô cũ")
st.markdown(
    '<p class="app-subtitle">Dữ liệu tự thu thập từ 4 trang rao bán xe cũ</p>',
    unsafe_allow_html=True,
)
if health_err:
    st.error(health_err)
elif health and not model_ready:
    st.info("Backend đang hoạt động nhưng mô hình chưa được nạp (`model_loaded = false`).")
elif using_dummy_model:
    st.warning(
        "Đang sử dụng mô hình giả (DummyRegressor) để chạy thử giao diện — "
        "kết quả dự đoán hiện chỉ mang tính minh hoạ."
    )

tab_predict, tab_market, tab_model = st.tabs(["Định giá xe", "Thị trường", "Mô hình"])

with tab_predict:
    col_form, col_result = st.columns([1.05, 1.0], gap="large")

    with col_form:
        with st.form("car", border=False):
            c1, c2 = st.columns(2)
            brand = c1.text_input("Hãng", "toyota")
            model = c2.text_input("Dòng xe", "Vios")
            year = c1.number_input("Năm sản xuất", 1990, current_year, min(2019, current_year))
            km = c2.number_input("Số km đã đi", 0, 1_000_000, 65_000, step=1_000)
            transmission = c1.selectbox("Hộp số", ["Số tự động", "Số tay"])
            fuel = c2.selectbox("Nhiên liệu", ["xăng", "dầu", "hybrid", "điện"])
            origin = c1.selectbox(
                "Xuất xứ",
                ["Lắp ráp trong nước", "Nhập khẩu"],
                index=None,
                placeholder="Bỏ trống nếu không rõ",
            )
            city = c2.text_input(
                "Tỉnh/thành",
                value="",
                placeholder="VD: Đà Nẵng, Hà Nội (tuỳ chọn)",
            ).strip() or None

            with st.expander("Thông số bổ sung (tuỳ chọn)"):
                e1, e2, e3 = st.columns(3)
                engine_l = e1.number_input(
                    "Dung tích (L)",
                    0.0,
                    10.0,
                    value=None,
                    step=0.1,
                    help="Tự bỏ qua nếu là xe điện",
                )
                seats = e2.number_input("Số chỗ", 2, 9, value=None)
                body_type = e3.text_input("Kiểu dáng", placeholder="Sedan, SUV...").strip() or None

            submitted = st.form_submit_button("Dự đoán giá", type="primary", width="stretch")

    with col_result:
        if submitted:
            if not brand.strip() or not model.strip():
                st.warning("Vui lòng nhập đầy đủ **Hãng** và **Dòng xe** trước khi dự đoán.")
            elif health and not model_ready:
                st.info("Mô hình chưa được nạp trên Backend (`model_loaded = false`), chưa thể dự đoán giá.")
            else:
                payload = dict(
                    brand=brand.strip(),
                    model=model.strip(),
                    year=year,
                    km=km,
                    origin=origin,
                    transmission=transmission,
                    fuel=fuel,
                    engine_l=None if fuel == "điện" else engine_l,
                    seats=seats,
                    city=city,
                    body_type=body_type,
                )
                try:
                    with st.spinner("Đang dự đoán..."):
                        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
                    if r.status_code == 503:
                        st.info("Mô hình chưa được nạp trên Backend, vui lòng thử lại sau.")
                        out = None
                    elif not r.ok:
                        st.error(format_api_error(r))
                        out = None
                    else:
                        out = r.json()
                except requests.exceptions.JSONDecodeError:
                    st.error("Backend trả về kết quả không hợp lệ.")
                except requests.RequestException:
                    st.error("Không nhận được dự đoán. Hãy kiểm tra kết nối tới Backend và thử lại.")
                else:
                    if out is not None:
                        try:
                            prediction_vnd = float(out["prediction"])
                            confidence = out.get("confidence")
                            contributions = out.get("top_features") or []
                            pred_is_dummy = bool(
                                out.get("is_dummy") is True
                                or out.get("model_source") == "dummy_model"
                            )
                        except (KeyError, TypeError, ValueError):
                            st.error("Backend trả về kết quả không hợp lệ.")
                        else:
                            st.metric("Giá dự đoán", format_millions(prediction_vnd))
                            if isinstance(confidence, dict) and "low" in confidence and "high" in confidence:
                                st.markdown(format_interval_line(confidence))
                            if pred_is_dummy and not using_dummy_model:
                                st.caption("Lưu ý: Kết quả trên được tạo từ mô hình giả (DummyRegressor).")

                            st.markdown("**Yếu tố ảnh hưởng nhiều nhất (SHAP)**")
                            if contributions:
                                render_shap_chart(contributions, dark_mode=dark_mode)
                            else:
                                st.info("Chưa có dữ liệu giải thích SHAP cục bộ (sẽ tích hợp cùng mô hình chính thức).")
        else:
            st.markdown("##### Giá dự đoán")
            st.caption(
                "Nhập thông tin xe ở cột bên trái và bấm **Dự đoán giá** để xem giá ước tính, "
                "khoảng giá tham khảo và 5 yếu tố ảnh hưởng nhất (SHAP)."
            )

with tab_market:
    render_market_tab(dark_mode=dark_mode)

with tab_model:
    render_model_tab(health, dark_mode=dark_mode)
