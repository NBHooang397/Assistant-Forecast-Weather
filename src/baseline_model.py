import pandas as pd
import sqlite3
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt 

def load_weather_data ( db_path:str = "data/weather_history.db", table_name:str = "hourly_weather") -> pd.DataFrame :
    with sqlite3.connect(db_path) as conn:
        query = f"SELECT * FROM {table_name}"
        df = pd.read_sql(query,conn)
        return df

def evaluate_baseline_model (df: pd.DataFrame) ->dict:
    features = ["hour", "relative_humidity_2m", "shortwave_radiation", "wind_speed_10m"]
    X = df[features]
    y = df["temperature_2m"]
    X_train, X_test, y_train, y_test = train_test_split (
        X, y, test_size = 0.2, random_state = 42
    )
    # Huấn luyện
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Dự đoán
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict (X_test)

    # Tính RMSE và R2 trên tập train và test
    train_rmse = np.sqrt (mean_squared_error(y_train, y_pred_train))
    train_r2 = r2_score(y_train, y_pred_train)
    
    test_rmse = np.sqrt (mean_squared_error(y_test, y_pred_test))
    test_r2 = r2_score(y_test, y_pred_test)

    print(
        f" Baseline Linear -> Train RMSE = {train_rmse:.4f}, Train R2 = {train_r2:.4f}, Test RMSE = {test_rmse:.4f}, Test R2 = {test_r2:.4f}"
    )
    return {
        "train_rmse" :train_rmse,
        "train_r2":train_r2,
        "test_rmse":test_rmse,
        "test_r2":test_r2,
    }
    
    # Vẽ biểu đồ
def plot_hour_underfitting (df: pd.DataFrame) ->None :
    X_hour = df[["hour"]]
    y = df["temperature_2m"]
    model_1d = LinearRegression()
    model_1d.fit(X_hour, y)

    hours_grid = pd.DataFrame({'hour': range(24)})
    y_line = model_1d.predict(hours_grid)

    plt.figure(figsize=(8, 5))
    plt.scatter(df["hour"], df["temperature_2m"], alpha=0.2, label="Dữ liệu thực tế")
    plt.plot(hours_grid["hour"], y_line, color="red", linewidth=2, label="Dự đoán Linear (bậc 1)")
    plt.xlabel("Giờ trong ngày (hour)")
    plt.ylabel("Nhiệt độ (°C)")
    plt.title("Quan sát Underfitting: Nhiệt độ theo giờ vs Linear Regression")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    df = load_weather_data()
    check = evaluate_baseline_model(df)
    plot_hour_underfitting(df)



