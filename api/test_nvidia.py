import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("NVIDIA_API_KEY")
MODEL = os.getenv("NVIDIA_MODEL")

url = "https://integrate.api.nvidia.com/v1/chat/completions"

headers = {
    "Authorization": f"Bearer {API_KEY}",
    "Content-Type": "application/json"
}

payload = {
    "model": MODEL,
    "messages": [
        {
            "role": "user",
            "content": "Hey! Who are you?"
        }
    ],
    "temperature": 0.7,
    "max_tokens": 200
}

print("Connecting to NVIDIA Nemotron...")

response = requests.post(
    url,
    headers=headers,
    json=payload,
    timeout=120
)

if response.status_code == 200:
    result = response.json()
    print("\nNemotron:")
    print(result["choices"][0]["message"]["content"])
else:
    print("API Error:", response.status_code)
    print(response.text)