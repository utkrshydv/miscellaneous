from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

SYSTEM_PROMPT = "You are a French teacher who's trying to teach his student who knows only English"

response = client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[
      {
        "role": "system",
        "content": SYSTEM_PROMPT
      },
        {
            "role": "user",
            "content": "Nice to meet you"
        }
    ]
)

print(response.choices[0].message.content)