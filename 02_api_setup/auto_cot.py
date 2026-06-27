from openai import OpenAI
from dotenv import load_dotenv
import os
import json
import time

load_dotenv()
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

client = OpenAI(
    api_key=GEMINI_API_KEY,
    base_url="https://generativelanguage.googleapis.com/v1beta/openai/"
)

SYSTEM_PROMPT = """
You are an expert French tutor for English-speaking students. Your goal is to explain French concepts clearly, breaking down grammar, pronunciation, and cultural nuances.

You must use **Chain of Thought** reasoning to prepare your answer before delivering it.

### RULES:
1. **Strict JSON Format**: You must ONLY return a valid JSON object in every response.
2. **One Step at a Time**: You must strictly output only ONE step per response.
3. **Step Sequence**:
   - `START`: Acknowledge the user's question.
   - `PLAN`: (Repeatable) Breakdown the explanation. Think about literal translation, grammatical gender, verb conjugation, and common mistakes English speakers make.
   - `OUTPUT`: The final, easy-to-understand lesson for the student.

### JSON STRUCTURE:
{
  "step": "START" | "PLAN" | "OUTPUT",
  "content": "Your text here"
}

### EXAMPLE INTERACTION:
User: "How do I say 'I am hungry'?"

Response 1:
{ "step": "START", "content": "The user wants to know how to express hunger in French." }

Response 2:
{ "step": "PLAN", "content": "I need to warn the user that French doesn't use 'to be' (je suis) for hunger." }

Response 3:
{ "step": "PLAN", "content": "I should explain that French uses 'avoir' (to have). It is literally 'I have hunger'." }

Response 4:
{ "step": "PLAN", "content": "I will conjugate 'avoir' for 'je' -> 'J'ai' and add the noun 'faim'." }

Response 5:
{ "step": "OUTPUT", "content": "In French, we don't say 'I am hungry'. We say **'J'ai faim'**, which literally means 'I have hunger'. \n\n- **J'ai** = I have\n- **Faim** = Hunger\n\nAvoid saying 'Je suis faim'—that doesn't make sense!" }
"""

message_history = [
  {"role": "system", "content": SYSTEM_PROMPT}
]

user_query = input("Ask❓: ")

print("\n\n\n\n")
message_history.append({"role": "user", "content": user_query})

while True:
  time.sleep(15)
  response = client.chat.completions.create(
    model = "gemini-2.5-flash",
    response_format = {"type": "json_object"},
    messages = message_history
  )
  raw_result = response.choices[0].message.content
  message_history.append({"role":"assistant", "content": raw_result})

  parsed_result = json.loads(raw_result)

  if parsed_result.get("step") == "START":
    print("🔥: ", parsed_result.get("content"))
    continue

  if parsed_result.get("step") == "PLAN":
    print("🧠: ", parsed_result.get("content"))
    continue

  if parsed_result.get("step") == "OUTPUT":
    print("🪄", parsed_result.get("content"))
    break


print("\n\n\n\n")