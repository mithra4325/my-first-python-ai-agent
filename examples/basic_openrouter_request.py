
import os
import requests
from dotenv import load_dotenv


# Load environment variables from .env
load_dotenv()

# Get API key
api_key = os.getenv("OPENROUTER_API_KEY")
print("API key loaded:", bool(api_key))
print("API key length:", len(api_key) if api_key else 0)

# API endpoint
url = "https://openrouter.ai/api/v1/chat/completions"

# Request headers
headers = {
    "Authorization": f"Bearer {api_key}",
    "Content-Type": "application/json"
}

# Request body
data = {
    "model": "nvidia/nemotron-3.5-super-vl:free",
    "messages": [
        {
            "role": "user",
            "content": "Hello! Say hi."
        }
    ]
}

# Send POST request
response = requests.post(
    url,
    headers=headers,
    json=data,
    timeout=60
)

# Check response
response.raise_for_status()

# Convert JSON response into Python dictionary
result = response.json()
print("MODEL USED:", result["model"])

# Extract AI's response
answer = result["choices"][0]["message"]["content"]

print("\nAI RESPONSE:")
print(answer)
