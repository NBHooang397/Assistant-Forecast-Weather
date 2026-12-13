import os
import requests
from dotenv import load_dotenv

def generate_weather_report (
    predicted_temp: float,
    inputs: dict,
    model_rmse: float,
    model_name: str ="gemini-4-hydrogen"
) ->str:
    """ Gọi Gemini REST API để sinh báo cáo phân tích từ kết quả mô hình ML theo hồi quy đa thức theo Ridge"""
    # Lấy và đọc api key
    load_dotenv()
    api_key =  os.getenv("GEMINI_API_KEY")
    if not api_key:
        return "Lỗi cấu hình: Chưa thiết lập biến môi trường GEMINI_API_KEY"
    
    #  Thiết kế prompt
    prompt = f"""
    Vai trò: Bạn là kỹ sư phân tích dữ liệu khí tượng và năng lượng.

    Dữ liệu mô phỏng:
    - Giờ trong ngày: {inputs['hour']}h
    - Độ ẩm tương đối: {inputs['relative_humidity_2m']}%
    - Bức xạ mặt trời: {inputs['shortwave_radiation']} W/m²
    - Tốc độ gió: {inputs['wind_speed_10m']} km/h
    - Nhiệt độ dự báo bởi mô hình Ridge: {predicted_temp:.2f} °C (Sai số Test RMSE: {model_rmse:.2f} °C)

    Nhiệm vụ:
    - Giải thích ngắn gọn vì sao nhiệt độ dự báo ở mức này dựa trên các thông số đầu vào.
    - Đề xuất 2–3 khuyến nghị vận hành hệ thống làm mát hoặc tiết kiệm năng lượng phù hợp.

    Ràng buộc:
    - Trả lời bằng tiếng Việt, ngắn gọn dưới 150 từ.
    - Trình bày bằng gạch đầu dòng rõ ràng.
    - Chỉ dựa trên số liệu được cung cấp, tuyệt đối không bịa thêm số liệu.
    """

    # Chuẩn bi URL endpoint
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent"
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key
    }
    payload = {
        "contents": [
            {
                "parts": [{"text": prompt}]
            }
        ]
    }

    # Gửi request bằng POST
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]
    except requests.exceptions.RequestException as e:
        return f"Lỗi khi gọi Gemini API: {e}"
    except (KeyError, IndexError):
        return "Lỗi: Không thể đọc nội dung phản hồi từ Gemini API."

if __name__ == "__main__":
    sample_inputs = {
        "hour": 13,
        "relative_humidity_2m": 65,
        "shortwave_radiation": 600,
        "wind_speed_10m": 10.0
    }
    report = generate_weather_report(
        predicted_temp=33.5,
        inputs=sample_inputs,
        model_rmse= 1.08
    )
    print("=== BÁO CÁO PHÂN TÍCH TỪ GEMINI ===")
    print(report)