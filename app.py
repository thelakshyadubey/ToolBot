from flask import Flask, request, jsonify
from flask_cors import CORS
from openai import OpenAI
import os, json, math, requests

app = Flask(__name__)
CORS(app)

# ── NVIDIA NIM client (OpenAI-compatible) ─────────────────────────────────────
client = OpenAI(
    base_url="https://integrate.api.nvidia.com/v1",
    api_key=os.environ["NVIDIA_API_KEY"]
)
MODEL = "meta/llama-3.3-70b-instruct"

# ── Tool definitions ──────────────────────────────────────────────────────────
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get real current weather for any city using Open-Meteo (free, no key). Returns temperature, wind speed and weather condition.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name, e.g. 'London' or 'Tokyo'"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_joke",
            "description": "Fetch a real random dad joke from icanhazdadjoke.com.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_country_info",
            "description": "Get real info about a country: population, capital, currency, languages, region.",
            "parameters": {
                "type": "object",
                "properties": {
                    "country": {"type": "string", "description": "Country name, e.g. 'India' or 'France'"}
                },
                "required": ["country"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a math expression. Supports +, -, *, /, **, sqrt, sin, cos, log, pi, e, abs.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. 'sqrt(144)' or '2**10 + 5'"}
                },
                "required": ["expression"]
            }
        }
    }
]

# ── Tool implementations (real APIs) ─────────────────────────────────────────

def get_weather(city: str) -> str:
    geo = requests.get(
        "https://geocoding-api.open-meteo.com/v1/search",
        params={"name": city, "count": 1, "language": "en", "format": "json"},
        timeout=10
    ).json()
    if not geo.get("results"):
        return f"City '{city}' not found."
    r = geo["results"][0]
    lat, lon, name, country = r["latitude"], r["longitude"], r["name"], r.get("country", "")
    wx = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat, "longitude": lon,
            "current": "temperature_2m,wind_speed_10m,weather_code",
            "timezone": "auto"
        },
        timeout=10
    ).json()
    cur = wx["current"]
    temp, wind, code = cur["temperature_2m"], cur["wind_speed_10m"], cur["weather_code"]
    wmo = {0:"Clear sky",1:"Mainly clear",2:"Partly cloudy",3:"Overcast",
           45:"Foggy",51:"Light drizzle",61:"Slight rain",63:"Moderate rain",
           65:"Heavy rain",71:"Slight snow",80:"Rain showers",95:"Thunderstorm"}
    condition = wmo.get(code, wmo.get((code//10)*10, f"Code {code}"))
    return f"Weather in {name}, {country}: {temp}°C, {condition}, Wind: {wind} km/h"


def get_joke() -> str:
    r = requests.get(
        "https://icanhazdadjoke.com/",
        headers={"Accept": "application/json", "User-Agent": "tool-agent-tester/1.0"},
        timeout=10
    ).json()
    return r.get("joke", "Couldn't fetch a joke right now.")


def get_country_info(country: str) -> str:
    r = requests.get(
        f"https://restcountries.com/v3.1/name/{country}",
        params={"fields": "name,capital,population,currencies,languages,region"},
        timeout=10
    )
    if r.status_code != 200:
        return f"Country '{country}' not found."
    data = r.json()[0]
    name = data["name"]["common"]
    capital = data.get("capital", ["N/A"])[0]
    pop = f"{data['population']:,}"
    region = data.get("region", "N/A")
    currencies = ", ".join(f"{v['name']} ({v.get('symbol','')})" for v in data.get("currencies",{}).values())
    languages = ", ".join(data.get("languages",{}).values())
    return f"{name}: Capital={capital}, Population={pop}, Region={region}, Currency={currencies}, Languages={languages}"


def calculate(expression: str) -> str:
    try:
        safe_env = {"__builtins__": {},
            "sqrt":math.sqrt,"pi":math.pi,"e":math.e,"sin":math.sin,
            "cos":math.cos,"tan":math.tan,"log":math.log,"log10":math.log10,
            "abs":abs,"round":round,"pow":math.pow,"ceil":math.ceil,"floor":math.floor}
        result = eval(expression.replace("^","**"), safe_env)
        return f"{expression} = {result}"
    except Exception as ex:
        return f"Error: {ex}"


def run_tool(name: str, args: dict) -> str:
    if name == "get_weather":      return get_weather(args["city"])
    if name == "get_joke":         return get_joke()
    if name == "get_country_info": return get_country_info(args["country"])
    if name == "calculate":        return calculate(args["expression"])
    return "Unknown tool"


# ── Agentic loop ──────────────────────────────────────────────────────────────

def run_agent(user_message: str):
    messages = [{"role": "user", "content": user_message}]
    tool_calls_log = []

    for _ in range(10):
        response = client.chat.completions.create(
            model=MODEL,
            messages=messages,
            tools=tools,
            tool_choice="auto",
            max_tokens=1024,
            temperature=0.2
        )
        msg = response.choices[0].message
        finish = response.choices[0].finish_reason

        # Serialize tool_calls to dict for JSON-safe logging
        tc_list = msg.tool_calls or []
        messages.append({
            "role": "assistant",
            "content": msg.content,
            "tool_calls": [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in tc_list
            ] if tc_list else None
        })

        if finish == "stop" or not tc_list:
            return msg.content or "", tool_calls_log

        for tc in tc_list:
            args = json.loads(tc.function.arguments)
            result = run_tool(tc.function.name, args)
            tool_calls_log.append({"tool": tc.function.name, "input": args, "result": result})
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Max iterations reached.", tool_calls_log


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "model": MODEL,
        "tools": [t["function"]["name"] for t in tools],
        "real_apis": ["open-meteo.com (weather)", "icanhazdadjoke.com (jokes)", "restcountries.com (country info)"]
    })

@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    if not data or "message" not in data:
        return jsonify({"error": "Missing 'message' in request body"}), 400
    reply, tool_calls = run_agent(data["message"])
    return jsonify({"response": reply, "tool_calls": tool_calls})

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=10000)
