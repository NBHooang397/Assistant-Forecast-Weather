# End-to-End Weather Simulation & AI Analyst

Hệ thống dự báo nhiệt độ phi tuyến từ dữ liệu khí tượng thực tế (**Open-Meteo Archive API**), kết hợp lưu trữ **SQLite**, mô hình **Hồi quy đa thức & Điều chuẩn (Polynomial, Ridge, Lasso)**, giao diện mô phỏng tương tác **Streamlit (What-if Analysis)** và **Trợ lý phân tích tự động bằng Gemini API**.

---

## 1. Kế thừa & Nâng cấp từ các dự án trước

Dự án này kết nối và mở rộng từ 2 repository nền tảng trước đó:
- **[Build-Datapipeline-with-OpenMeteo_API](https://github.com/NBHooang397/Build-Datapipeline-with-OpenMeteo_API.git):** Nâng cấp từ xuất CSV tĩnh sang quy trình ETL chuẩn lưu vào **SQLite** (`hourly_weather`), tự động làm sạch (`dropna`, `drop_duplicates`) và trích xuất đặc trưng thời gian (`hour`, `day_of_year`).
- **[Linear_Regression_ML](https://github.com/NBHooang397/Linear_Regression_ML.git):** Nâng cấp từ Hồi quy tuyến tính bậc 1 lên **Cyclical Feature Engineering (`sin/cos`)**, **Polynomial Regression** kèm **Ridge ($L_2$) / Lasso ($L_1$)** (cài đặt cả từ gốc bằng `NumPy` lẫn `scikit-learn` `Pipeline` + `GridSearchCV` chống *Data Leakage*), và triển khai giao diện mô phỏng kèm GenAI.

---

## 2. Kiến trúc hệ thống & Cấu trúc thư mục

```text
Open-Meteo Archive API ──▶ ETL Pipeline (SQLite) ──▶ Feature Engineering (sin/cos)
                                                               │
                                                               ▼
Streamlit Dashboard (What-if Analysis) ◀── ML Pipeline (Poly / Ridge / Lasso)
        │
        ▼
Gemini REST API (Structured 4-Part Prompt) ──▶ Báo cáo khuyến nghị vận hành
```

```text
Forecast Weather Assistant/
├── assets/
│   ├── underfitting_baseline.jpg   # Biểu đồ quan sát Underfitting của Baseline bậc 1
│   ├── streamlit_dashboard.png     # Ảnh demo giao diện mô phỏng & bảng 4 mô hình
│   └── genai_report.png            # Ảnh demo báo cáo phân tích từ Gemini AI
├── data/
│   └── weather_history.db          # SQLite database (tự tạo khi chạy pipeline, gitignored)
├── src/
│   ├── data_pipeline.py            # Chặng 1: Kéo dữ liệu Open-Meteo API -> SQLite
│   ├── baseline_model.py           # Chặng 1: Mô hình Linear Regression Baseline & biểu đồ Underfitting
│   ├── poly_regularization.py      # Chặng 2: Cyclical Features, Poly+Ridge GD từ gốc (NumPy) & sklearn Pipeline + GridSearchCV
│   └── genai_analyst.py            # Chặng 3: Prompt Engineering có cấu trúc gọi Gemini REST API
├── app.py                          # Chặng 3: Giao diện mô phỏng tương tác Streamlit (có Cache)
├── .env.example                    # Mẫu biến môi trường (GEMINI_API_KEY)
├── requirements.txt
└── README.md
```

---

## 3. Kết quả thực nghiệm (Dữ liệu TP.HCM năm 2023 — 8.760 giờ)

Tập dữ liệu được chia **80% Train – 20% Test** (`random_state=42`) với 4 biến khí tượng đầu vào (`hour` / `hours_sin`, `hours_cos`, `relative_humidity_2m`, `shortwave_radiation`, `wind_speed_10m`) để dự báo `temperature_2m` (°C).

### 3.1. Quan sát Underfitting ở mô hình Baseline bậc 1
Nhiệt độ trong ngày biến thiên theo hình sóng (giảm về sáng, đạt đỉnh lúc 13h–15h, giảm dần về tối). Mô hình Linear Regression bậc 1 chỉ tạo được đường thẳng cứng nhắc nên không thể khớp với đường cong thực tế:

![Quan sát Underfitting Baseline](assets/underfitting_baseline.jpg)

### 3.2. Bảng so sánh thực nghiệm các mô hình

| Mô hình | Cấu hình & Đặc trưng | Train RMSE (°C) | Test RMSE (°C) | Test $R^2$ | Ghi chú nổi bật |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Linear Regression (Baseline)** | `hour` thô + 3 biến khí tượng | 1.3859 | 1.4292 | 0.7710 | Mốc cơ sở (*Underfitting*) |
| **Linear Regression (Cyclical)** | `hours_sin/cos` + 3 biến | 1.3111 | 1.3452 | 0.7972 | Giảm ~0.084 °C nhờ đặc trưng chu kỳ |
| **Polynomial GD *(NumPy scratch)*** | Bậc 3 (15 cột), Z-score, Early Stopping | 1.2598 | 1.2713 | 0.8188 | Nổ `NaN` ở epoch 11 nếu không chuẩn hóa |
| **Polynomial (`sklearn`)** | Bậc 5 (251 cột có tích chéo) | 1.0178 | 1.0833 | 0.8685 | Train/Test bắt đầu giãn (*Overfitting*) |
| **Polynomial Ridge (`sklearn`)** | **Bậc 5, $\alpha = 0.01$ (phạt $L_2$)** | **1.0325** | **1.0811** | **0.8690** | **Tốt nhất trên tập Test** |
| **Polynomial Lasso (`sklearn`)** | Bậc 5, $\alpha = 0.01$ (phạt $L_1$) | 1.1167 | 1.1364 | 0.8552 | Tự động chọn lọc đặc trưng |

> **Kết quả tối ưu siêu tham số & phân tích chuyên sâu:**
> - **5-Fold `GridSearchCV` trên tập Train** (tránh *Test Leakage*) tìm được cấu hình tối ưu: `degree = 5`, `alpha = 0.001` với **Best CV RMSE = 1.0534 °C**.
> - **Thử nghiệm Gradient Descent tự viết bằng NumPy:** Khi không chuẩn hóa $x^3$, gradient bùng nổ gây tràn số `NaN/Inf` ngay tại **epoch 11**; sau khi chuẩn hóa Z-score (chỉ học $\mu, \sigma$ trên Train) kết hợp *Early Stopping* và *Learning Rate Decay*, hàm mất mát hội tụ mượt mà.
> - **So sánh trọng số Ridge vs Lasso (bậc 5, $\alpha = 0.1$, 251 đặc trưng):** `Ridge` giữ nguyên cả 251 trọng số (`0` trọng số bằng `0`), trong khi `Lasso` ép **243 / 251** trọng số về đúng `0` (*Feature Selection*).

---

## 4. Demo Giao diện Mô phỏng & Trợ lý GenAI

### Giao diện What-if Analysis & Bảng so sánh 4 mô hình (`Streamlit`)
![Streamlit Dashboard](assets/streamlit_dashboard.png)

### Trợ lý phân tích tự động bằng Gemini API (Prompt 4 thành phần)
![Gemini AI Analyst Report](assets/genai_report.png)

---

## 5. Hướng dẫn cài đặt & chạy local

### Bước 1: Tạo môi trường ảo và cài đặt thư viện
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Bước 2: Cấu hình API Key cho Gemini
Tạo file `.env` từ mẫu `.env.example` và điền khóa API của bạn:
```bash
cp .env.example .env
# Mở .env và điền: GEMINI_API_KEY=your_actual_api_key
```

### Bước 3: Chạy Data Pipeline tạo cơ sở dữ liệu SQLite
```bash
python src/data_pipeline.py
```

### Bước 4: (Tùy chọn) Chạy lại các thí nghiệm ML ở Terminal
```bash
python src/baseline_model.py
python src/poly_regularization.py
```

### Bước 5: Khởi chạy giao diện mô phỏng Streamlit
```bash
streamlit run app.py
```
Truy cập địa chỉ hiển thị trên Terminal (mặc định `http://localhost:8501`) để trải nghiệm mô phỏng thời tiết và trợ lý Gemini AI.
