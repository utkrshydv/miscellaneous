from dotenv import load_dotenv
from openai import OpenAI
from datetime import datetime
import json
import requests
import os

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

client = OpenAI(
    api_key=GROQ_API_KEY,
    base_url="https://api.groq.com/openai/v1"
)


def run_command(cmd: str):
    result = os.system(cmd)
    return result


def get_weather(city):

    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1"
    geo = requests.get(geo_url).json()

    lat = geo["results"][0]["latitude"]
    lon = geo["results"][0]["longitude"]

    weather_url = (
        f"https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}&current_weather=true"
    )

    weather = requests.get(weather_url).json()

    return weather.get("current_weather", {})


available_tools = {
    "get_weather": get_weather,
    "run_command": run_command
}

SYSTEM_PROMPT = f"""
    You are an helpfull AI Assistant who is specialized in resolving user query.
    You work on start, plan, action, observe mode.

    For the given user query and available tools, plan the step by step execution, based on the planning,
    select the relevant tool from the available tool. and based on the tool selection you perform an action to call the tool.

    Wait for the observation and based on the observation from the tool call resolve the user query.

    Rules:
    - Follow the Output JSON Format.
    - Always perform one step at a time and wait for next input
    - Carefully analyse the user query

    Output JSON Format:
    {{
        "step": "string",
        "content": "string",
        "function": "The name of function if the step is action",
        "input": "The input parameter for the function",
    }}

    Available Tools:
    - "get_weather": Takes a city name as an input and returns the current weather for the city
    - "run_command": Takes linux command as a string and executes the command and returns the output after executing it.

    Example:
    User Query: What is the weather of new york?
    Output: {{ "step": "plan", "content": "The user is interseted in weather data of new york" }}
    Output: {{ "step": "plan", "content": "From the available tools I should call get_weather" }}
    Output: {{ "step": "action", "function": "get_weather", "input": "new york" }}
    Output: {{ "step": "observe", "output": "12 Degree Cel" }}
    Output: {{ "step": "output", "content": "The weather for new york seems to be 12 degrees." }}

"""

messages = [
    {"role": "system", "content": SYSTEM_PROMPT}
]

while True:
    query = input("> ")
    messages.append({"role": "user", "content": query})

    while True:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            response_format={"type": "json_object"},
            messages=messages
        )

        messages.append(
            {"role": "assistant", "content": response.choices[0].message.content})
        parsed_response = json.loads(response.choices[0].message.content)

        if parsed_response.get("step") == "plan":
            print(f"🧠: {parsed_response.get("content")}")
            continue

        if parsed_response.get("step") == "action":
            tool_name = parsed_response.get("function")
            tool_input = parsed_response.get("input")

            print(f"🛠️: Calling Tool:{tool_name} with input {tool_input}")

            if tool_name in available_tools:
                output = available_tools[tool_name](tool_input)
                messages.append({"role": "user", "content": json.dumps(
                    {"step": "observe", "output": output})})
                continue

        if parsed_response.get("step") == "output":
            print(f"🤖: {parsed_response.get("content")}")
            break


# ============================================================
# PYDANTIC STANDARDIZATION NOTES (AGENT STRUCTURED OUTPUT)
# ============================================================

"""
WHY USE PYDANTIC HERE?
----------------------
LLMs return plain text. Even if we ask for JSON, they can:

- return invalid JSON
- miss fields
- return wrong data types
- return empty responses

Pydantic helps us VALIDATE and STANDARDIZE the model output.

Instead of trusting raw JSON from the LLM:

    json.loads(raw_content)

we define a strict schema and validate against it.


--------------------------------------------------------------
1️⃣ DEFINE A STRUCTURED RESPONSE MODEL
--------------------------------------------------------------

from pydantic import BaseModel
from typing import Optional, Literal

class AgentResponse(BaseModel):
    step: Literal["plan", "action", "observe", "output"]
    content: Optional[str] = None
    function: Optional[str] = None
    input: Optional[str] = None
    output: Optional[dict] = None


What this does:

- Forces "step" to only be specific values
- Prevents unexpected fields
- Ensures predictable structure
- Converts JSON → Python object safely


--------------------------------------------------------------
2️⃣ PARSING FLOW (CURRENT APPROACH)
--------------------------------------------------------------

LLM response:

    raw_content = response.choices[0].message.content

Validation:

    parsed_response = AgentResponse.model_validate_json(raw_content)

This means:

    LLM TEXT
        ↓
    JSON parsing
        ↓
    Pydantic validation
        ↓
    Safe Python object


If JSON is invalid:

    ValidationError is raised


--------------------------------------------------------------
3️⃣ WHY NOT use response.choices[0].message.parsed ?
--------------------------------------------------------------

Some providers (OpenAI native models) support:

    response.choices[0].message.parsed

This means:

- API enforces schema internally
- SDK returns a ready Pydantic object

BUT:

- Groq/OpenAI-compatible APIs often do NOT fully support this.
- It may return None or fail unpredictably.

Therefore for Groq we usually do:

    AgentResponse.model_validate_json(...)


--------------------------------------------------------------
4️⃣ SAFETY CHECKS YOU SHOULD ALWAYS ADD
--------------------------------------------------------------

Before parsing:

    if not raw_content or raw_content.strip() == "":
        print("Empty model response")
        break

Always wrap validation:

    try:
        parsed_response = AgentResponse.model_validate_json(raw_content)
    except ValidationError:
        print("Invalid JSON from model")
        break


--------------------------------------------------------------
5️⃣ MENTAL MODEL (IMPORTANT)
--------------------------------------------------------------

model_validate_json()
    -> YOU validate after receiving output

message.parsed
    -> API validates before giving output


--------------------------------------------------------------
6️⃣ WHY THIS MATTERS IN AGENTS
--------------------------------------------------------------

Agent logic depends on predictable structure:

    plan → action → observe → output

If structure breaks:
    - tool calling fails
    - loops break
    - app crashes

Pydantic ensures every step follows a known schema.


--------------------------------------------------------------
7️⃣ BIG LIMITATION (PROMPT-BASED JSON)
--------------------------------------------------------------

Even with Pydantic:

- smaller models may ignore JSON format
- model may send incomplete output

This is why production systems prefer:

    Native Tool Calling / Function Calling

instead of prompt-enforced JSON.


--------------------------------------------------------------
8️⃣ SIMPLE SUMMARY
--------------------------------------------------------------

Without Pydantic:
    LLM text → trust blindly → crash risk

With Pydantic:
    LLM text → validation → safe structure

Pydantic does NOT make the model smarter.
It only protects your program from bad outputs.
"""
# ============================================================