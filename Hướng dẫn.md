# Lộ Trình Học Tập & Thực Hành: End-to-End Weather Simulation & AI Analyst

> **Dành cho AI Assistant (Antigravity):**
> File này là giáo án thực hành cá nhân hóa cho người học đang chuyển từ **Hồi quy tuyến tính (Linear Regression)** lên **Hồi quy đa thức (Polynomial Regression) & Điều chuẩn (Regularization)**, đồng thời hướng tới vị trí **AI Engineer Intern**.
>
> **Nguyên tắc hướng dẫn BẮT BUỘC cho Antigravity:**
> 1. **KHÔNG viết hộ toàn bộ code hoàn chỉnh.** Luôn yêu cầu người học tự điền vào các vị trí `# TODO` hoặc `___`.
> 2. **Phương pháp Socratic:** Khi người học gặp lỗi hoặc bí ý tưởng, hãy đặt câu hỏi gợi mở hoặc giải thích lại bản chất toán học/logic thay vì đưa ngay đáp án.
> 3. **Kiểm tra theo từng chặng:** Chỉ chuyển sang Chặng tiếp theo khi người học đã chạy thành công code ở Chặng hiện tại và trả lời đúng các câu hỏi kiểm tra hiểu bài (Checkpoint).

---

## Tổng Quan Dự Án & Kiến Trúc Thư Mục

**Mục tiêu:** Xây dựng hệ thống dự báo nhiệt độ/năng lượng phi tuyến từ dữ liệu thời tiết thực tế (Open-Meteo API), kết hợp giao diện mô phỏng tương tác (Streamlit) và trợ lý phân tích tự động bằng GenAI (Prompt Engineering).

### Cấu trúc thư mục chuẩn
```text
weather-poly-simulation/
├── data/
│   └── weather_history.db        # SQLite database lưu dữ liệu sạch
├── src/
│   ├── data_pipeline.py          # Chặng 1: Kéo dữ liệu từ Open-Meteo API -> SQLite
│   ├── baseline_model.py         # Chặng 1: Mô hình Linear Regression (Bậc 1)
│   ├── poly_regularization.py    # Chặng 2: Feature Engineering, Poly, Ridge, Lasso
│   └── genai_analyst.py          # Chặng 3: Prompt Engineering gọi LLM API
├── app.py                        # Chặng 3: Giao diện mô phỏng Streamlit
├── requirements.txt
└── README.md                     # Ghi lại bảng so sánh thực nghiệm
```

---

## CHẶNG 1: Xây Khung Data Pipeline & Chạy Baseline (Underfitting)

### 1. Kiến thức nền tảng cần nắm
* **ETL Pipeline & SQLite:** Thay vì lưu dữ liệu vào file `.csv` tĩnh dễ bị ghi đè hoặc trùng lặp, ta dùng cơ sở dữ liệu nhẹ `SQLite` để lưu trữ có cấu trúc, dễ truy vấn bằng SQL và dễ cập nhật dữ liệu mới.
* **Mô hình Baseline (Cơ sở):** Trong Machine Learning, trước khi dùng thuật toán phức tạp, ta luôn xây dựng một mô hình đơn giản nhất (ở đây là Hồi quy tuyến tính bậc 1: $\hat{y} = w_1 x_1 + \dots + w_n x_n + b$) làm mốc so sánh.
* **Hiện tượng Underfitting (Chưa khớp):** Nhiệt độ trong ngày biến thiên theo hình đường cong (sáng mát, trưa nóng, tối mát). Một đường thẳng bậc 1 không thể uốn cong để ôm sát dữ liệu này, dẫn đến sai số lớn trên cả tập Train và tập Test.
* **Thước đo đánh giá:**
  * **MSE (Mean Squared Error):** $\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$
  * **RMSE (Root Mean Squared Error):** $\text{RMSE} = \sqrt{\text{MSE}}$ (cùng đơn vị với nhiệt độ $^\circ\text{C}$, dễ diễn giải).
  * **Hệ số xác định $R^2$:** Đo lường tỷ lệ phương sai của dữ liệu mà mô hình giải thích được (càng gần $1$ càng tốt).

### 2. Thực hành điền khuyết

#### Bước 1.1: Data Pipeline (`src/data_pipeline.py`)
```python
import requests
import pandas as pd
import sqlite3

def fetch_weather_data(lat: float, lon: float, start_date: str, end_date: str) -> pd.DataFrame:
    """Kéo dữ liệu lịch sử theo giờ từ Open-Meteo Archive API."""
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        # TODO 1: Điền danh sách các biến cần lấy: temperature_2m, relative_humidity_2m, shortwave_radiation, wind_speed_10m
        "hourly": [___],
        "timezone": "Asia/Ho_Chi_Minh"
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()["hourly"]
    
    # TODO 2: Chuyển dict `data` thành DataFrame và ép kiểu cột `time` sang datetime
    df = pd.DataFrame(___)
    df["time"] = pd.to_datetime(___)
    return df

def clean_and_save_to_sqlite(df: pd.DataFrame, db_path: str = "data/weather_history.db"):
    """Làm sạch dữ liệu thiếu và lưu vào bảng `hourly_weather` trong SQLite."""
    # TODO 3: Xử lý giá trị bị thiếu (missing values) bằng dropna() hoặc interpolate()
    df_clean = ___
    
    # TODO 4: Tạo thêm cột `hour` (0-23) và `day_of_year` (1-366) từ cột `time`
    df_clean["hour"] = ___
    df_clean["day_of_year"] = ___
    
    # TODO 5: Kết nối tới SQLite và lưu DataFrame vào bảng `hourly_weather`
    with sqlite3.connect(db_path) as conn:
        df_clean.to_sql("hourly_weather", conn, if_exists="replace", index=False)
```

#### Bước 1.2: Chạy Baseline Linear Regression (`src/baseline_model.py`)
```python
import sqlite3
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

# TODO 1: Đọc toàn bộ dữ liệu từ bảng `hourly_weather` trong SQLite
with sqlite3.connect("data/weather_history.db") as conn:
    df = pd.read_sql("SELECT * FROM hourly_weather", conn)

# TODO 2: Chọn đặc trưng đầu vào X (hour, relative_humidity_2m, shortwave_radiation, wind_speed_10m) và nhãn y (temperature_2m)
X = df[___]
y = df[___]

# TODO 3: Chia tập dữ liệu theo tỷ lệ 80% Train - 20% Test (random_state=42)
X_train, X_test, y_train, y_test = train_test_split(___)

# TODO 4: Khởi tạo, huấn luyện LinearRegression và dự đoán trên tập Train & Test
model = ___
model.fit(___)
y_pred_train = ___
y_pred_test = ___

# TODO 5: Tính toán và in ra RMSE và R2 cho cả tập Train và tập Test
train_rmse = np.sqrt(mean_squared_error(___))
test_rmse = np.sqrt(mean_squared_error(___))
print(f"Baseline Linear -> Train RMSE: {train_rmse:.4f} | Test RMSE: {test_rmse:.4f} | Test R2: {r2_score(y_test, y_pred_test):.4f}")
```

**Checkpoint Chặng 1 (Trả lời cho Antigravity trước khi sang Chặng 2):**
1. Tại sao kết quả $R^2$ hoặc RMSE của mô hình bậc 1 lại chưa tốt khi dự đoán theo biến `hour`?
2. Vẽ biểu đồ scatter giữa `hour` (trục X) và `temperature_2m` (trục Y) cùng đường dự đoán của mô hình bậc 1 để quan sát trực tiếp hiện tượng Underfitting.

---

## CHẶNG 2: Hồi Quy Đa Thức (Polynomial Regression) & Điều Chuẩn (Ridge / Lasso)

### 1. Kiến thức nền tảng cần nắm
* **Đặc trưng chu kỳ (Cyclical Feature Engineering):** Giờ `23:00` và `00:00` thực tế rất gần nhau, nhưng về mặt số học $23$ và $0$ lại cách rất xa nhau. Ta biến đổi cột `hour` thành 2 cột mới:
  $$\text{hour\_sin} = \sin\left(\frac{2\pi \cdot \text{hour}}{24}\right), \quad \text{hour\_cos} = \cos\left(\frac{2\pi \cdot \text{hour}}{24}\right)$$
* **Hồi quy đa thức (Polynomial Regression):** Mở rộng không gian đặc trưng bằng cách tạo ra các lũy thừa và tích chéo của biến gốc (ví dụ với bậc $d=2$: từ $x_1, x_2$ tạo ra $x_1^2, x_2^2, x_1 x_2$). Bản chất mô hình vẫn tuyến tính theo trọng số $w$, nhưng tạo ra đường cong phi tuyến theo $x$.
* **Chuẩn hóa dữ liệu (Feature Scaling) & Chống rò rỉ dữ liệu (Data Leakage):**
  * Khi nâng lên bậc cao ($x^3, x^4$), giá trị đặc trưng sẽ phình to rất nhanh, gây mất ổn định số học. Bắt buộc phải chuẩn hóa bằng `StandardScaler` ($z = \frac{x - \mu}{\sigma}$).
  * **Quy tắc vàng:** Chỉ gọi `.fit_transform()` trên tập **Train**, và chỉ gọi `.transform()` trên tập **Test** (không được dùng thông tin của tập Test để tính $\mu, \sigma$).
* **Overfitting & Điều chuẩn (Regularization):** Khi bậc đa thức quá cao, mô hình học thuộc cả nhiễu (trọng số $w_i$ trở nên cực lớn), dẫn đến `Train RMSE` rất nhỏ nhưng `Test RMSE` vọt lên cao. Để khắc phục, ta thêm thành phần phạt vào hàm mất mát MSE:
  * **Ridge Regression (Phạt L2):**
    $$J(w) = \text{MSE} + \alpha \sum_{j=1}^{p} w_j^2$$
    *Tác dụng:* Ép các trọng số $w_j$ nhỏ lại gần $0$, giúp đường cong mượt mà hơn, rất hiệu quả khi các biến đa thức có tương quan mạnh (đa cộng tuyến).
  * **Lasso Regression (Phạt L1):**
    $$J(w) = \text{MSE} + \alpha \sum_{j=1}^{p} |w_j|$$
    *Tác dụng:* Có khả năng ép chính xác nhiều trọng số dư thừa về đúng bằng $0$, giúp tự động chọn lọc đặc trưng (Feature Selection).

### 2. Thực hành điền khuyết (`src/poly_regularization.py`)

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_squared_error, r2_score

def add_cyclical_features(df: pd.DataFrame) -> pd.DataFrame:
    """Biến đổi đặc trưng thời gian thành dạng chu kỳ sin/cos."""
    df = df.copy()
    # TODO 1: Tạo cột hour_sin và hour_cos theo công thức ở phần lý thuyết
    df["hour_sin"] = np.sin(___)
    df["hour_cos"] = np.cos(___)
    return df

def build_and_evaluate_models(X_train, X_test, y_train, y_test, degree: int = 3, alpha: float = 1.0):
    """
    Sử dụng sklearn Pipeline để gom 3 bước: PolynomialFeatures -> StandardScaler -> Model
    giúp tự động tránh Data Leakage.
    """
    models = {
        "Linear (Baseline)": LinearRegression(),
        # TODO 2: Khởi tạo Pipeline cho Polynomial thuần (không phạt)
        f"Polynomial (deg={degree})": Pipeline([
            ("poly", PolynomialFeatures(degree=___, include_bias=False)),
            ("scaler", ___),
            ("reg", ___)
        ]),
        # TODO 3: Khởi tạo Pipeline cho Ridge Regression với hệ số phạt alpha
        f"Ridge (deg={degree}, alpha={alpha})": Pipeline([
            ("poly", ___),
            ("scaler", ___),
            ("reg", Ridge(alpha=___))
        ]),
        # TODO 4: Khởi tạo Pipeline cho Lasso Regression với hệ số phạt alpha
        f"Lasso (deg={degree}, alpha={alpha})": Pipeline([
            ("poly", ___),
            ("scaler", ___),
            ("reg", Lasso(alpha=___, max_iter=10000))
        ])
    }

    results = []
    for name, model in models.items():
        # TODO 5: Huấn luyện model trên (X_train, y_train) và dự đoán trên cả Train & Test
        ___
        train_rmse = ___
        test_rmse = ___
        test_r2 = ___
        results.append({
            "Model": name,
            "Train RMSE": round(train_rmse, 4),
            "Test RMSE": round(test_rmse, 4),
            "Test R2": round(test_r2, 4)
        })
        
    return pd.DataFrame(results), models
```

**Checkpoint Chặng 2 (Trả lời cho Antigravity trước khi sang Chặng 3):**
1. Hãy thử chạy với `degree = 1, 2, 3, 5`. Ở bậc nào thì bắt đầu xuất hiện dấu hiệu Overfitting?
2. So sánh trọng số (`model.named_steps['reg'].coef_`) giữa `Ridge` và `Lasso`: có bao nhiêu trọng số bị `Lasso` ép về đúng bằng $0$?
3. Tại sao ta nên dùng `Pipeline` của scikit-learn thay vì tự gọi `fit_transform` rời rạc bên ngoài?

---

## CHẶNG 3: Mô Phỏng Tương Tác (Streamlit) & Trợ Lý GenAI (Prompt Engineering)

### 1. Kiến thức nền tảng cần nắm
* **Interactive Simulation:** Thay vì chỉ xuất ra con số tĩnh trong terminal, một kỹ sư AI/ML cần tạo giao diện cho phép người dùng cuối (hoặc kỹ sư vận hành) thay đổi các biến đầu vào (*What-if Analysis*) và quan sát phản ứng của mô hình theo thời gian thực.
* **Prompt Engineering cấu trúc:** Để LLM trả về bản phân tích kỹ thuật chính xác, không bịa đặt số liệu (hallucination), Prompt gửi lên API cần tuân theo 4 thành phần chuẩn:
  1. **Role (Vai trò):** Bạn là kỹ sư phân tích dữ liệu khí tượng và năng lượng.
  2. **Context & Data (Dữ liệu thực tế):** Truyền trực tiếp kết quả dự đoán từ mô hình ML (nhiệt độ dự báo, thông số giả lập, sai số RMSE).
  3. **Task (Nhiệm vụ):** Giải thích xu hướng và đề xuất khuyến nghị vận hành hệ thống làm mát/năng lượng.
  4. **Constraints (Ràng buộc):** Ngắn gọn dưới 150 từ, gạch đầu dòng rõ ràng, chỉ dựa trên số liệu cung cấp.

### 2. Thực hành điền khuyết

#### Bước 3.1: Module GenAI Auto-Analyst (`src/genai_analyst.py`)
```python
import os
import requests

def generate_weather_report(predicted_temp: float, inputs: dict, model_rmse: float) -> str:
    """Gọi LLM API (OpenRouter hoặc Gemini) để sinh báo cáo phân tích từ kết quả ML."""
    api_key = os.getenv("OPENROUTER_API_KEY") # Hoặc GEMINI_API_KEY
    
    # TODO 1: Thiết kế Prompt theo cấu trúc 4 thành phần (Role, Data, Task, Constraints)
    prompt = f"""
    Vai trò: ___
    Dữ liệu mô phỏng:
    - Giờ trong ngày: {inputs['hour']}h
    - Độ ẩm: {inputs['humidity']}%
    - Bức xạ mặt trời: {inputs['radiation']} W/m2
    - Nhiệt độ dự báo bởi mô hình Ridge: {predicted_temp:.2f} °C (Sai số RMSE: {model_rmse:.2f} °C)
    
    Nhiệm vụ: ___
    Ràng buộc: ___
    """
    
    # TODO 2: Gửi POST request tới LLM API và trả về chuỗi văn bản kết quả
    # (Lưu ý: Xử lý ngoại lệ try/except nếu chưa có API key hoặc lỗi mạng)
    ___
```

#### Bước 3.2: Giao diện mô phỏng (`app.py`)
```python
import streamlit as st
import pandas as pd
# TODO 1: Import các hàm huấn luyện từ src/poly_regularization.py và src/genai_analyst.py

st.set_page_config(page_title="Weather & Energy ML Simulation", layout="wide")
st.title("Hệ thống Mô phỏng Thời tiết (Polynomial Regression & GenAI)")

# Thanh bên (Sidebar) để cấu hình mô hình
st.sidebar.header("Cấu hình Mô hình ML")
# TODO 2: Tạo slider cho người dùng chọn bậc đa thức `degree` (1 đến 5) và hệ số phạt `alpha` (0.01 đến 100.0)
degree = st.sidebar.slider(___)
alpha = st.sidebar.number_input(___)

# Khu vực giả lập thông số (What-if Analysis)
st.subheader("1. Giả lập thông số đầu vào")
col1, col2, col3 = st.columns(3)
with col1:
    hour = st.slider("Giờ trong ngày", 0, 23, 13)
with col2:
    humidity = st.slider("Độ ẩm (%)", 10, 100, 65)
with col3:
    radiation = st.slider("Bức xạ mặt trời (W/m²)", 0, 1000, 600)

# TODO 3: Đưa thông số giả lập qua mô hình Ridge đã huấn luyện để dự đoán nhiệt độ
# và hiển thị bằng st.metric()
___

# TODO 4: Hiển thị bảng so sánh thực nghiệm (Train RMSE, Test RMSE, Test R2) giữa 4 mô hình
___

# TODO 5: Tạo nút bấm "Phân tích bằng AI" gọi hàm generate_weather_report() và hiển thị kết quả
if st.button("Tạo báo cáo phân tích với GenAI"):
    ___
```

---

## Checklist Nghiệm Thu & Tối Ưu CV (Nộp Bosch Vietnam)

Trước khi đẩy dự án lên GitHub và gắn vào CV, hãy tự kiểm tra các tiêu chí sau:
- [ ] Code sạch, không lưu cứng API key (sử dụng file `.env` và đưa `.env` vào `.gitignore`).
- [ ] Có file `requirements.txt` liệt kê đầy đủ thư viện.
- [ ] File `README.md` trình bày rõ:
  - Dẫn link kế thừa từ 2 repo cũ (`Linear_Regression_ML` và `Build-Datapipeline-with-OpenMeteo_API`).
  - **Bảng so sánh thực nghiệm** (Train RMSE, Test RMSE, $R^2$) giữa Linear, Polynomial, Ridge và Lasso.
  - Ảnh chụp màn hình hoặc GIF demo giao diện Streamlit đang chạy mô phỏng.