import numpy as np
import streamlit as st
from sklearn.model_selection import train_test_split

from src.baseline_model import load_weather_data
from src.poly_regularization import add_cyclical_features, build_and_evaluate_models
from src.genai_analyst import generate_weather_report

# Cấu hình trang
st.set_page_config(
    page_title="Weather Forecast Assistant",
    layout = "wide"
)
st.title("Hệ thống AI hỗ trợ dự báo thời tiết theo thuật toán hồi quy tuyến tính")

# Lưu cache với dự liệu lớn
@st.cache_data
def load_and_split_data():
    df = load_weather_data()
    df = add_cyclical_features(df)

    features = [
        "hours_sin",
        "hours_cos",
        "relative_humidity_2m",
        "shortwave_radiation",
        "wind_speed_10m",
    ]
    X = df[features].to_numpy(dtype = float)
    y = df["temperature_2m"].to_numpy(dtype = float)

    return train_test_split(X, y, test_size=0.2, random_state = 42)

@st.cache_resource
def get_trained_models (degree: int, alpha:float):
    X_train, X_test, y_train, y_test = load_and_split_data()
    return build_and_evaluate_models(X_train, X_test, y_train, y_test, degree, alpha)

# Thanh chỉnh sửa cấu hình degree và alpha
st.sidebar.header("Cấu hình tham số mô hình ML")
degree = st.sidebar.slider("Bậc đa thức Degree", min_value=1, max_value=5, value=5, step=1)
alpha = st.sidebar.select_slider("Hệ số phạt Alpha (Regularization)", options=[0.001, 0.01, 0.1, 1.0, 10.0, 100.0], value=0.01)

# Lấy dữ liệu từ cache 
results_df, trained_models = get_trained_models(degree, alpha)
ridge_key = f"Polynomial Ridge(deg={degree})"
ridge_model = trained_models[ridge_key]

# Lấy Test RMSE và Test R2 của mô hình Ridge từ bảng kết quả
ridge_row = results_df[results_df["Model"] == ridge_key].iloc[0]
ridge_rmse = float(ridge_row["Test RMSE"])
ridge_r2 = float(ridge_row["Test R2"])


# Khu vực 1: Giả lập thông số đầu vào (What-if Analysis)
st.subheader("1. Giả lập thông số đầu vào (What-if Analysis)")
col1, col2, col3, col4 = st.columns(4)
with col1:
    hour = st.slider("Giờ trong ngày (h)", 0, 23, 13)
with col2:
    humidity = st.slider("Độ ẩm tương đối (%)", 10, 100, 65)
with col3:
    radiation = st.slider("Bức xạ mặt trời (W/m²)", 0, 1000, 600)
with col4:
    wind_speed = st.slider("Tốc độ gió (km/h)", 0.0, 40.0, 10.0, step=0.5)

# Biến đổi hour -> sin/cos và ghép đúng thứ tự 5 đặc trưng dạng mảng 2D
hour_sin = np.sin(2 * np.pi * hour / 24)
hour_cos = np.cos(2 * np.pi * hour / 24)
X_sim = np.array([[hour_sin, hour_cos, humidity, radiation, wind_speed]], dtype=float)

predicted_temp = float(ridge_model.predict(X_sim)[0])

# Hiển thị kết quả dự báo nổi bật
m1, m2, m3 = st.columns(3)
with m1:
    st.metric("Nhiệt độ dự báo (Ridge)", f"{predicted_temp:.2f} °C")
with m2:
    st.metric("Sai số kiểm thử (Test RMSE)", f"± {ridge_rmse:.4f} °C")
with m3:
    st.metric("Độ phù hợp (Test R²)", f"{ridge_r2:.4f}")


# 5. Khu vực 2: Bảng so sánh thực nghiệm 4 mô hình
st.subheader("2. Bảng so sánh thực nghiệm 4 mô hình")
st.dataframe(results_df, use_container_width=True, hide_index=True)


# 6. Khu vực 3: Trợ lý Phân tích GenAI (Gemini)
st.subheader("3. Trợ lý Phân tích Tự động (Gemini AI)")
if st.button("Tạo báo cáo phân tích với GenAI", type="primary"):
    sim_inputs = {
        "hour": hour,
        "relative_humidity_2m": humidity,
        "shortwave_radiation": radiation,
        "wind_speed_10m": wind_speed,
    }
    with st.spinner("Gemini đang phân tích dữ liệu mô phỏng..."):
        report = generate_weather_report(
            predicted_temp=predicted_temp,
            inputs=sim_inputs,
            model_rmse=ridge_rmse,
        )
    st.markdown(report)