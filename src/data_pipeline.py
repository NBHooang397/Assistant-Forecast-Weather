import requests 
import pandas as pd
import sqlite3

def fetch_weather_data ( lat: float , lon: float, start_date: str, end_date: str) -> pd.DataFrame :
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": lat,
        "longitude": lon,
        "start_date": start_date,
        "end_date": end_date,
        "hourly":["temperature_2m","relative_humidity_2m", "shortwave_radiation", "wind_speed_10m"],
        "timezone": "Asia/Ho_Chi_Minh"
    }
    response = requests.get(url,params = params)
    response.raise_for_status()
    data = response.json()["hourly"]

    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(df["time"])
    return df

def clean_and_save_to_sqlite ( df: pd.DataFrame, db_path = "data/weather_history.db") ->None:
    # Xoá các dữ liệu trùng hoặc thiếu
    df = df.dropna(). drop_duplicates().copy()
    # Thêm 2 cột giờ và ngày dạng 1-365
    df["hour"] = df["time"].dt.hour
    df["day_of_year"] = df["time"].dt.dayofyear
    # Kết nối SQLite
    with sqlite3.connect(db_path) as conn:
        df.to_sql(
            name = "hourly_weather",
            con = conn,
            if_exists = "replace",
            index = False

        )

if __name__ == "__main__":
    df = fetch_weather_data(10.8231, 106.6297,"2023-01-01","2023-12-31")
    clean_and_save_to_sqlite(df)
    print(df.head(5))