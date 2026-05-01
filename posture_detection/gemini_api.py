import base64
import requests
import json

API_KEY = "AIzaSyCxmkCRAYVcPm1tB3U4r8lW2EzrVD_2S4U"  # Replace with your Gemini API key

def analyze_image_with_gemini(image_path, prompt):
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={API_KEY}"

    with open(image_path, "rb") as img:
        image_base64 = base64.b64encode(img.read()).decode("utf-8")

    request_body = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {
                        "inline_data": {
                            "mime_type": "image/jpeg",
                            "data": image_base64
                        }
                    }
                ]
            }
        ]
    }

    headers = {"Content-Type": "application/json"}
    response = requests.post(endpoint, headers=headers, json=request_body)
    if response.status_code != 200:
        raise Exception(f"Gemini API failed: {response.status_code} - {response.text}")

    return response.json()["candidates"][0]["content"]["parts"][0]["text"]
