from numpy.testing import clear_and_catch_warnings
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
        "hourly": ["temperature_2m", "relative_humidity_2m", "shortwave_radiation", "wind_speed_10m"],
        "timezone": "Asia/Ho_Chi_Minh"
    }
    response = requests.get(url, params=params)
    response.raise_for_status()
    data = response.json()["hourly"]

    df = pd.DataFrame(data)
    df["time"] = pd.to_datetime(data["time"])
    return df


def clean_and_save_to_sqlite(df: pd.DataFrame, db_path: str = "data/weather_history.db"):
    """Làm sạch dữ liệu thiếu và lưu vào bảng `hourly_weather` trong SQLite."""
    df_clean = df.dropna().copy()
    df_clean["hour"] = df_clean["time"].dt.hour
    df_clean["day_of_year"] = df_clean["time"].dt.dayofyear

 
    with sqlite3.connect(db_path) as conn:
        df_clean.to_sql("hourly_weather", conn, if_exists="replace", index=False)


if __name__ == "__main__":

    data = fetch_weather_data(lat=10.8231, lon=106.6297,start_date= "2026-09-01", end_date = "2026-12-01")
    clean_and_save_to_sqlite(data)
    print(len(data))

