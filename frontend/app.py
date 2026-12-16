"""Streamlit UI: Định giá ô tô cũ (3 tab: Định giá xe, Thị trường, Mô hình).

Form nhập xe bên trái -> gọi Backend POST /predict -> hiển thị giá dự đoán,
khoảng giá tham khảo và biểu đồ SHAP bên phải.

Chạy:  streamlit run frontend/app.py   (Backend chạy trước ở cổng 8000)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
MERGED_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "cars_merged.csv"
TEST_METRICS_PATH = PROJECT_ROOT / "results" / "test_metrics.json"
CV_RESULTS_PATH = PROJECT_ROOT / "results" / "cv_results.csv"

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

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 2rem;
        max-width: 1120px;
    }
    .app-subtitle {
        color: #64748b;
        font-size: 0.95rem;
        margin-top: -0.6rem;
        margin-bottom: 1rem;
    }
    .interval-text {
        color: #64748b;
        font-size: 0.92rem;
        margin-top: -0.5rem;
        margin-bottom: 1.25rem;
    }
    div.stButton > button[kind="primary"],
    div.stFormSubmitButton > button[kind="primary"] {
        background-color: #2557a7;
        border-color: #2557a7;
        font-weight: 600;
        padding: 0.55rem 1rem;
    }
    div.stButton > button[kind="primary"]:hover,
    div.stFormSubmitButton > button[kind="primary"]:hover {
        background-color: #1d4687;
        border-color: #1d4687;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 1.5rem;
        border-bottom: 1px solid #e2e8f0;
    }
    .stTabs [aria-selected="true"] {
        color: #2557a7 !important;
        font-weight: 600;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        background-color: #2557a7 !important;
    }
</style>
"""


def format_millions(vnd: float) -> str:
    """Đổi giá VND sang chuỗi triệu đồng dễ đọc."""
    return f"{vnd / 1e6:,.0f} triệu VND"


def format_interval_line(confidence: dict) -> str:
    """Tạo dòng khoảng giá tham khảo theo sai số."""
    low_m = float(confidence["low"]) / 1e6
    high_m = float(confidence["high"]) / 1e6
    method = confidence.get("method")
    margin_pct = confidence.get("margin_pct")
    if method == "quantile":
        detail = "theo quantile model"
    elif isinstance(margin_pct, (int, float)):
        suffix = "mặc định" if method == "default_mape" else "trên tập test/CV"
        detail = f"theo sai số ±{margin_pct * 100:.1f}% {suffix}"
    else:
        detail = "theo sai số trên tập test"
    return f"Khoảng tham khảo: **{low_m:,.0f} – {high_m:,.0f} triệu** ({detail})"


def render_shap_chart(contributions: list[dict]) -> None:
    """Vẽ biểu đồ cột ngang SHAP đối xứng quanh trục 0 (xanh = tăng giá, xám = giảm giá)."""
    df = pd.DataFrame(contributions)
    if df.empty or not {"feature", "contribution"}.issubset(df.columns):
        return
    df = df.copy()
    df["label"] = df["feature"].map(lambda name: FEATURE_LABELS.get(str(name), str(name)))
    df["abs_val"] = df["contribution"].abs()
    df["direction"] = df["contribution"].apply(lambda v: "Tăng giá" if v >= 0 else "Giảm giá")
    df = df.sort_values("abs_val", ascending=False)

    bars = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=3)
        .encode(
            x=alt.X("contribution:Q", title=None, axis=alt.Axis(grid=False)),
            y=alt.Y("label:N", sort=df["label"].tolist(), title=None),
            color=alt.Color(
                "direction:N",
                legend=None,
                scale=alt.Scale(domain=["Tăng giá", "Giảm giá"], range=["#2557a7", "#9aa5b1"]),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Đặc trưng"),
                alt.Tooltip("contribution:Q", title="Đóng góp (SHAP)", format="+.4f"),
                alt.Tooltip("direction:N", title="Ảnh hưởng"),
            ],
        )
    )
    zero_rule = alt.Chart(pd.DataFrame({"x": [0]})).mark_rule(color="#cbd5e1", strokeWidth=1.5).encode(x="x:Q")
    chart = (bars + zero_rule).properties(height=max(190, len(df) * 40)).configure_view(strokeWidth=0)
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


def render_market_tab() -> None:
    """Tab Thị trường: thống kê từ cars_merged.csv nếu đã gộp dữ liệu."""
    if MERGED_DATA_PATH.exists():
        df = pd.read_csv(MERGED_DATA_PATH)
        k1, k2, k3 = st.columns(3)
        k1.metric("Tổng số tin sau làm sạch", f"{len(df):,}")
        if "brand" in df.columns:
            k2.metric("Số hãng xe", f"{df['brand'].nunique():,}")
        if "price_vnd" in df.columns:
            k3.metric("Giá trung vị", format_millions(float(df["price_vnd"].median())))

        if {"brand", "price_vnd"}.issubset(df.columns):
            st.markdown("#### Top 10 hãng xe phổ biến")
            top_brands = (
                df.groupby("brand", as_index=False)
                .agg(so_tin=("price_vnd", "count"), gia_trung_vi=("price_vnd", "median"))
                .sort_values("so_tin", ascending=False)
                .head(10)
            )
            chart = (
                alt.Chart(top_brands)
                .mark_bar(color="#2557a7", cornerRadiusEnd=3)
                .encode(
                    x=alt.X("so_tin:Q", title="Số lượng tin"),
                    y=alt.Y("brand:N", sort="-x", title="Hãng xe"),
                    tooltip=[
                        alt.Tooltip("brand:N", title="Hãng"),
                        alt.Tooltip("so_tin:Q", title="Số tin"),
                        alt.Tooltip("gia_trung_vi:Q", title="Giá trung vị (VND)", format=",.0f"),
                    ],
                )
                .properties(height=320)
            )
            st.altair_chart(chart, width="stretch")
    else:
        st.info("Chưa có file `data/processed/cars_merged.csv`. Sau khi nhóm gộp dữ liệu, biểu đồ thị trường sẽ tự hiển thị tại đây.")
        sources = pd.DataFrame(
            [
                {"Nguồn dữ liệu": "Bonbanh", "URL": "bonbanh.com"},
                {"Nguồn dữ liệu": "Oto.com.vn", "URL": "oto.com.vn"},
                {"Nguồn dữ liệu": "Carpla", "URL": "carpla.vn"},
                {"Nguồn dữ liệu": "Muaban", "URL": "muaban.net"},
                {"Nguồn dữ liệu": "Chợ Tốt Xe", "URL": "xe.chotot.com (API)"},
            ]
        )
        st.dataframe(sources, hide_index=True, width="stretch")


def render_model_tab(health: dict | None) -> None:
    """Tab Mô hình: trạng thái API, chỉ số đánh giá và bảng so sánh CV."""
    st.markdown("#### Trạng thái hệ thống")
    if health:
        c1, c2 = st.columns(2)
        c1.metric("Backend API", health["status"].upper())
        c2.metric("Mô hình", "Đã nạp" if health["model_loaded"] else "Chưa nạp")
    else:
        st.warning(f"Chưa kết nối được Backend tại `{API_URL}`.")

    st.markdown("#### Chỉ số trên tập test (`results/test_metrics.json`)")
    if TEST_METRICS_PATH.exists():
        metrics = json.loads(TEST_METRICS_PATH.read_text(encoding="utf-8"))
        cols = st.columns(min(4, max(1, len(metrics))))
        for col, (key, val) in zip(cols, list(metrics.items())[:4]):
            formatted = f"{val:,.4f}" if isinstance(val, float) else str(val)
            col.metric(key.upper(), formatted)
    else:
        st.info("Chưa có `results/test_metrics.json` (hiện đang dùng mô hình tạm và sai số mặc định ±15%).")

    if CV_RESULTS_PATH.exists():
        st.markdown("#### So sánh các mô hình (GroupKFold CV)")
        st.dataframe(pd.read_csv(CV_RESULTS_PATH), hide_index=True, width="stretch")


st.set_page_config(page_title="Định giá ô tô cũ", page_icon="🚗", layout="wide")
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

health, health_err = fetch_health()

st.title("Định giá ô tô cũ")
st.markdown(
    '<p class="app-subtitle">Dữ liệu tự thu thập từ 5 trang rao bán xe cũ</p>',
    unsafe_allow_html=True,
)
if health_err:
    st.error(health_err)

tab_predict, tab_market, tab_model = st.tabs(["Định giá xe", "Thị trường", "Mô hình"])

with tab_predict:
    col_form, col_result = st.columns([1.05, 1.0], gap="large")

    with col_form:
        with st.form("car", border=False):
            c1, c2 = st.columns(2)
            brand = c1.text_input("Hãng", "toyota")
            model = c2.text_input("Dòng xe", "Vios")
            year = c1.number_input("Năm sản xuất", 1990, 2030, 2019)
            km = c2.number_input("Số km", 0, 2_000_000, 65_000, step=1_000)
            transmission = c1.selectbox("Hộp số", ["Số tự động", "Số tay"])
            fuel = c2.selectbox("Nhiên liệu", ["xăng", "dầu", "hybrid", "điện"])
            origin = c1.selectbox(
                "Xuất xứ",
                ["Lắp ráp trong nước", "Nhập khẩu"],
                index=0,
            )
            city = c2.text_input("Tỉnh/thành", "Đà Nẵng").strip() or None

            with st.expander("Thông số bổ sung (tuỳ chọn)"):
                e1, e2, e3 = st.columns(3)
                engine_l = e1.number_input(
                    "Dung tích (L)", 0.0, 10.0, value=None, step=0.1,
                    help="Tự bỏ qua nếu là xe điện",
                )
                seats = e2.number_input("Số chỗ", 2, 50, value=None)
                body_type = e3.text_input("Kiểu dáng", placeholder="Sedan, SUV...").strip() or None

            submitted = st.form_submit_button("Dự đoán giá", type="primary", width="stretch")

    with col_result:
        if submitted:
            payload = dict(
                brand=brand,
                model=model,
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
                r.raise_for_status()
                out = r.json()
                prediction_vnd = float(out["prediction"])
                confidence = out.get("confidence")
                contributions = out.get("top_features") or []
            except requests.HTTPError as exc:
                st.error(f"Lỗi {exc.response.status_code}: {exc.response.text}")
            except requests.exceptions.JSONDecodeError:
                st.error("Backend trả về kết quả không hợp lệ.")
            except requests.RequestException:
                st.error("Không nhận được dự đoán. Hãy kiểm tra kết nối tới Backend và thử lại.")
            except (KeyError, TypeError, ValueError):
                st.error("Backend trả về kết quả không hợp lệ.")
            else:
                st.metric("Giá dự đoán", format_millions(prediction_vnd))
                if isinstance(confidence, dict) and "low" in confidence and "high" in confidence:
                    st.markdown(format_interval_line(confidence))

                st.markdown("**Yếu tố ảnh hưởng nhiều nhất (SHAP)**")
                if contributions:
                    render_shap_chart(contributions)
                else:
                    st.info("Chưa có dữ liệu giải thích SHAP cho mô hình hiện tại.")
        else:
            st.markdown("##### Giá dự đoán")
            st.caption("Nhập thông tin xe ở cột bên trái và bấm **Dự đoán giá** để xem giá ước tính, khoảng giá tham khảo và các yếu tố ảnh hưởng (SHAP).")

with tab_market:
    render_market_tab()

with tab_model:
    render_model_tab(health)
