from pathlib import Path
import os
from dotenv import load_dotenv
from google import genai

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env", override=True)

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

if not API_KEY:
    raise ValueError("GEMINI_API_KEY not found")

print("Gemini key loaded:", bool(API_KEY))
print("Gemini key length:", len(API_KEY))
print("Gemini key preview:", API_KEY[:5] + "*****")

client = genai.Client(api_key=API_KEY)

MODEL = "gemini-3.5-flash-lite"


def generate_response(message):
    response = client.models.generate_content(
        model=MODEL,
        contents=message
    )
    return response.text


def stream_response(message):
    for chunk in client.models.generate_content_stream(
        model=MODEL,
        contents=message
    ):
        if chunk.text:
            yield chunk.text