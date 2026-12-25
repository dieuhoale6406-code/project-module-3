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
from datetime import date

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="Định giá ô tô cũ", page_icon="🚗")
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
    brand = c1.text_input("Hãng (slug)", "toyota")
    model = c2.text_input("Dòng xe", "Vios")
    year = c1.number_input("Năm sản xuất", 1990, date.today().year, 2019)
    km = c2.number_input("Số km đã đi", 0, 1_000_000, 60_000, step=1_000)
    origin = c1.selectbox("Xuất xứ", ["Lắp ráp trong nước", "Nhập khẩu"], index=None)
    transmission = c2.selectbox("Hộp số", ["Số tự động", "Số tay"])
    fuel = c1.selectbox("Nhiên liệu", ["xăng", "dầu", "hybrid", "điện"])
    engine_l = c2.number_input("Dung tích (L)", 0.0, 10.0, value=None, step=0.1)
    seats = c1.number_input("Số chỗ", 2, 9, value=None)
    city = c2.text_input("Tỉnh/Thành").strip() or None
    body_type = c1.text_input("Kiểu dáng (ví dụ Sedan, SUV)").strip() or None
    submitted = st.form_submit_button("Dự đoán giá")

if submitted:
    payload = dict(brand=brand, model=model, year=year, km=km, origin=origin,
                   transmission=transmission, fuel=fuel,
                   engine_l=None if fuel == "điện" else engine_l, seats=seats, city=city,
                   body_type=body_type)
    try:
        with st.spinner("Đang dự đoán..."):
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=10)
        r.raise_for_status()
        out = r.json()
        price_millions = out["prediction"] / 1e6
        contributions = out["top_features"]
    except requests.HTTPError as exc:
        st.error(f"Lỗi {exc.response.status_code}: {exc.response.text}")
    except requests.exceptions.JSONDecodeError:
        st.error("Backend trả về kết quả không hợp lệ.")
    except requests.RequestException:
        st.error("Không nhận được dự đoán. Hãy kiểm tra kết nối tới Backend và thử lại.")
    except (KeyError, TypeError):
        st.error("Backend trả về kết quả không hợp lệ.")
    else:
        st.metric("Giá dự đoán", f"{price_millions:,.0f} triệu VND")
        if contributions:
            st.bar_chart(contributions, x="feature", y="contribution")
