"""Streamlit UI: Form nhập xe -> gọi Backend /predict -> hiển thị giá, khoảng giá và biểu đồ top features.

API_URL trỏ tới FastAPI khi giao diện và mô hình chạy trên hai máy khác nhau.
Payload dùng cùng tên trường và đơn vị với CarInput ở backend/schemas.py.
Với xe điện, gửi null ở trường dung tích động cơ đốt trong.
prediction và khoảng giá (confidence.low, confidence.high) có đơn vị VND;
phép chia 1e6 chỉ phục vụ hiển thị theo triệu đồng.

Chạy:  streamlit run frontend/app.py   (Backend phải chạy trước ở cổng 8000)
"""
from __future__ import annotations

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

FEATURE_LABELS = {
    "brand": "Hãng xe",
    "model": "Dòng xe",
    "year": "Năm sản xuất",
    "car_age": "Tuổi xe",
    "km": "Số km đã đi",
    "km_per_year": "Số km / năm",
    "origin": "Xuất xứ",
    "transmission": "Hộp số",
    "fuel": "Nhiên liệu",
    "engine_l": "Dung tích (L)",
    "seats": "Số chỗ",
    "city": "Tỉnh/Thành",
    "body_type": "Kiểu dáng",
}


def format_millions(vnd: float) -> str:
    """Đổi giá VND sang chuỗi triệu đồng dễ đọc."""
    return f"{vnd / 1e6:,.0f} triệu VND"


def format_confidence_caption(confidence: dict) -> str:
    """Tạo chú thích ngắn cho phương pháp tính khoảng giá."""
    method = confidence.get("method")
    margin_pct = confidence.get("margin_pct")
    if method == "quantile":
        return "Phương pháp: Quantile model"
    if isinstance(margin_pct, (int, float)):
        suffix = " (mặc định)" if method == "default_mape" else " (MAPE)"
        return f"Biên độ: ±{margin_pct * 100:.1f}%{suffix}"
    return ""


def render_top_features_chart(contributions: list[dict]) -> None:
    """Vẽ biểu đồ cột ngang các đặc trưng ảnh hưởng mạnh nhất (tăng giá = xanh, giảm giá = đỏ)."""
    df = pd.DataFrame(contributions)
    if df.empty or not {"feature", "contribution"}.issubset(df.columns):
        return
    df = df.copy()
    df["label"] = df["feature"].map(lambda name: FEATURE_LABELS.get(str(name), str(name)))
    df["abs_val"] = df["contribution"].abs()
    df["direction"] = df["contribution"].apply(lambda v: "Tăng giá" if v >= 0 else "Giảm giá")
    df = df.sort_values("abs_val", ascending=False)

    chart = (
        alt.Chart(df)
        .mark_bar()
        .encode(
            x=alt.X("contribution:Q", title="Mức đóng góp (SHAP)"),
            y=alt.Y("label:N", sort="-x", title="Đặc trưng"),
            color=alt.Color(
                "direction:N",
                title="Ảnh hưởng",
                scale=alt.Scale(domain=["Tăng giá", "Giảm giá"], range=["#2e7d32", "#c62828"]),
            ),
            tooltip=[
                alt.Tooltip("label:N", title="Đặc trưng"),
                alt.Tooltip("contribution:Q", title="Đóng góp", format="+.4f"),
                alt.Tooltip("direction:N", title="Ảnh hưởng"),
            ],
        )
        .properties(height=max(180, len(df) * 38))
    )
    st.altair_chart(chart, width="stretch")


st.set_page_config(page_title="Định giá ô tô cũ", page_icon="🚗", layout="centered")
st.title("🚗 Định giá ô tô cũ")

try:
    response = requests.get(f"{API_URL}/health", timeout=3)
    response.raise_for_status()
    health = response.json()
    st.caption(f"Backend: {health['status']} · model_loaded = {health['model_loaded']}")
except requests.RequestException:
    st.error(f"Không kết nối được Backend tại {API_URL}")
except (KeyError, TypeError):
    st.error("Backend trả về trạng thái không hợp lệ.")

with st.form("car"):
    c1, c2 = st.columns(2)
    brand = c1.text_input("Hãng (slug)", "toyota", placeholder="VD: toyota, kia, mazda")
    model = c2.text_input("Dòng xe", "Vios", placeholder="VD: Vios, CX-5, Accent")
    year = c1.number_input("Năm sản xuất", 1990, 2030, 2019)
    km = c2.number_input("Số km đã đi", 0, 2_000_000, 60_000, step=1_000)
    origin = c1.selectbox("Xuất xứ", ["Lắp ráp trong nước", "Nhập khẩu"], index=None, placeholder="Chọn xuất xứ (tuỳ chọn)")
    transmission = c2.selectbox("Hộp số", ["Số tự động", "Số tay"])
    fuel = c1.selectbox("Nhiên liệu", ["xăng", "dầu", "hybrid", "điện"])
    engine_l = c2.number_input(
        "Dung tích (L)", 0.0, 10.0, value=None, step=0.1,
        help="Bỏ trống nếu là xe điện",
    )
    seats = c1.number_input("Số chỗ", 2, 50, value=None)
    city = c2.text_input("Tỉnh/Thành", placeholder="VD: Đà Nẵng, Hà Nội, TP.HCM").strip() or None
    body_type = c1.text_input("Kiểu dáng", placeholder="VD: Sedan, SUV, Hatchback").strip() or None
    submitted = st.form_submit_button("Dự đoán giá", type="primary")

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
        st.subheader("Kết quả định giá")
        has_interval = (
            isinstance(confidence, dict)
            and "low" in confidence
            and "high" in confidence
        )
        if has_interval:
            m1, m2 = st.columns(2)
            m1.metric("Giá dự đoán", format_millions(prediction_vnd))
            low_m = float(confidence["low"]) / 1e6
            high_m = float(confidence["high"]) / 1e6
            m2.metric("Khoảng giá tham khảo", f"{low_m:,.0f} – {high_m:,.0f} triệu VND")
            note = format_confidence_caption(confidence)
            if note:
                st.caption(note)
        else:
            st.metric("Giá dự đoán", format_millions(prediction_vnd))

        st.subheader("Các yếu tố ảnh hưởng (Top features)")
        if contributions:
            render_top_features_chart(contributions)
        else:
            st.info("Chưa có dữ liệu giải thích SHAP cho mô hình hiện tại.")
