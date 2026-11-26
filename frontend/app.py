"""Streamlit UI: nhập thông tin xe -> gọi Backend /predict -> hiển thị giá dự đoán.

API_URL trỏ tới FastAPI khi giao diện và mô hình chạy trên hai máy khác nhau.
Form gom các thay đổi của cùng một xe thành một lần gửi dự đoán.
Payload dùng cùng tên trường và đơn vị với CarInput ở backend/schemas.py.
Với xe điện, gửi null ở trường dung tích động cơ đốt trong.
prediction có đơn vị VND; phép chia chỉ phục vụ hiển thị theo triệu đồng.
Phần giải thích xuất hiện khi API trả về đóng góp cho chiếc xe vừa nhập.

Chạy:  streamlit run frontend/app.py   (Backend phải chạy trước ở cổng 8000)
"""
import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Định giá ô tô cũ", page_icon="🚗")
st.title("🚗 Định giá ô tô cũ")

try:
    health = requests.get(f"{API_URL}/health", timeout=3).json()
    st.caption(f"Backend: {health['status']} · model_loaded = {health['model_loaded']}")
except requests.RequestException:
    st.error(f"Không kết nối được Backend tại {API_URL}")

with st.form("car"):
    c1, c2 = st.columns(2)
    brand = c1.text_input("Hãng (slug)", "toyota")
    model = c2.text_input("Dòng xe", "Vios")
    year = c1.number_input("Năm sản xuất", 1990, 2030, 2019)
    km = c2.number_input("Số km đã đi", 0, 2_000_000, 60_000, step=1_000)
    origin = c1.selectbox("Xuất xứ", ["Lắp ráp trong nước", "Nhập khẩu"])
    transmission = c2.selectbox("Hộp số", ["Số tự động", "Số tay"])
    fuel = c1.selectbox("Nhiên liệu", ["xăng", "dầu", "hybrid", "điện"])
    engine_l = c2.number_input("Dung tích (L)", 0.0, 10.0, 1.5, step=0.1)
    seats = c1.number_input("Số chỗ", 2, 50, 5)
    city = c2.text_input("Tỉnh/Thành", "Đà Nẵng")
    submitted = st.form_submit_button("Dự đoán giá")

if submitted:
    payload = dict(brand=brand, model=model, year=year, km=km, origin=origin,
                   transmission=transmission, fuel=fuel,
                   engine_l=None if fuel == "điện" else engine_l, seats=seats, city=city)
    with st.spinner("Đang dự đoán..."):
        r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
    if r.ok:
        out = r.json()
        st.metric("Giá dự đoán", f"{out['prediction'] / 1e6:,.0f} triệu VND")
        if out["top_features"]:
            st.bar_chart({f["feature"]: f["contribution"] for f in out["top_features"]})
    else:
        st.error(f"Lỗi {r.status_code}: {r.text}")
