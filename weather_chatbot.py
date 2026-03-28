"""
Conversational Weather Explanation Bot
Uses the Multi-Agent XAI Pipeline to answer weather questions interactively.
Supports:
  - Querying historical case studies by location or event type
  - Entering custom weather data for on-the-fly explanation
  - Follow-up questions about the current weather context
"""

import os
import re
import json
import time
import requests
import pandas as pd
import numpy as np
from pathlib import Path

# ─── Config ───
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"
DATA_DIR = Path(__file__).parent
CASES_CSV = DATA_DIR / "weather_historical_cases.csv"
SAMPLE_CSV = DATA_DIR / "weather_sample_data.csv"

# ═══════════════════════════════════════════════════════════
# METEOROLOGICAL THRESHOLDS (IMD Standards)
# ═══════════════════════════════════════════════════════════
RAINFALL_TH = {"no_rain": 0.1, "light": 7.5, "moderate": 35.5,
               "heavy": 64.4, "very_heavy": 115.5, "extremely_heavy": 204.4}
TEMP_TH = {"severe_cold": 4.0, "cold_wave": 10.0, "cool": 20.0,
            "normal_max": 35.0, "hot": 40.0, "extreme_heat": 45.0}
WIND_TH = {"calm": 2.0, "light": 5.0, "moderate": 10.0,
            "strong": 17.0, "gale": 25.0, "storm": 33.0}
PRESSURE_TH = {"cyclonic": 995.0, "very_low": 1000.0, "low": 1005.0,
                "normal_high": 1018.0, "high": 1025.0}
COMPASS_DIRS = ["N","NNE","NE","ENE","E","ESE","SE","SSE",
                "S","SSW","SW","WSW","W","WNW","NW","NNW"]


def classify_rainfall(mm):
    if mm < RAINFALL_TH["no_rain"]: return "no rainfall"
    if mm <= RAINFALL_TH["light"]: return "light rainfall"
    if mm <= RAINFALL_TH["moderate"]: return "moderate rainfall"
    if mm <= RAINFALL_TH["heavy"]: return "heavy rainfall"
    if mm <= RAINFALL_TH["very_heavy"]: return "very heavy rainfall"
    return "extremely heavy rainfall"

def classify_temperature(c):
    if c < TEMP_TH["severe_cold"]: return "severe cold wave"
    if c < TEMP_TH["cold_wave"]: return "cold wave"
    if c < TEMP_TH["cool"]: return "cool"
    if c <= TEMP_TH["normal_max"]: return "normal"
    if c <= TEMP_TH["hot"]: return "hot"
    if c <= TEMP_TH["extreme_heat"]: return "heat wave"
    return "extreme heat wave"

def classify_wind(ms):
    if ms < WIND_TH["calm"]: return "calm"
    if ms < WIND_TH["light"]: return "light"
    if ms < WIND_TH["moderate"]: return "moderate"
    if ms < WIND_TH["strong"]: return "strong"
    if ms < WIND_TH["gale"]: return "gale-force"
    return "storm-force"

def classify_pressure(hpa):
    if hpa < PRESSURE_TH["cyclonic"]: return "very low (cyclonic)"
    if hpa < PRESSURE_TH["very_low"]: return "very low"
    if hpa < PRESSURE_TH["low"]: return "low"
    if hpa < PRESSURE_TH["normal_high"]: return "normal"
    if hpa < PRESSURE_TH["high"]: return "high"
    return "very high"

def degrees_to_compass(deg):
    return COMPASS_DIRS[round(deg / 22.5) % 16]


def interpret_data(row):
    temp = float(row["temperature_2m"])
    dp = float(row["dewpoint_2m"])
    rh = float(row["relative_humidity"])
    precip = float(row["total_precipitation_24h"])
    ws = float(row["wind_speed_10m"])
    wd = float(row["wind_direction_10m"])
    pres = float(row["mean_sea_level_pressure"])
    cc = float(row["total_cloud_cover"])
    sr = float(row["surface_solar_radiation"])

    interp = {
        "location": row.get("location", "Unknown"),
        "date": row.get("date", "Unknown"),
        "temp_c": temp, "temp_class": classify_temperature(temp),
        "dewpoint_c": dp, "dewpoint_depression": round(temp - dp, 1),
        "rh_pct": rh, "precip_mm": precip,
        "precip_class": classify_rainfall(precip),
        "wind_ms": ws, "wind_class": classify_wind(ws),
        "wind_dir_compass": degrees_to_compass(wd),
        "pressure_hpa": pres, "pressure_class": classify_pressure(pres),
        "cloud_frac": cc,
        "cloud_class": ("clear" if cc < 0.2 else "partly cloudy" if cc < 0.5
                        else "mostly cloudy" if cc < 0.8 else "overcast"),
        "solar_wm2": sr,
    }

    risk_flags = []
    if temp >= 40 and rh < 30: risk_flags.append("HEAT_WAVE")
    if pres < 1000 and ws >= 20: risk_flags.append("CYCLONE_RISK")
    if precip >= 115.5: risk_flags.append("FLOOD_RISK")
    if rh >= 95 and ws < 3 and temp < 15: risk_flags.append("DENSE_FOG")
    if temp < 10: risk_flags.append("COLD_WAVE")
    if ws >= 25: risk_flags.append("DESTRUCTIVE_WIND")
    interp["risk_flags"] = risk_flags

    lines = [
        f"Location: {interp['location']} | Date: {interp['date']}",
        f"Temperature: {temp}C ({interp['temp_class']}) | Dewpoint: {dp}C",
        f"Humidity: {rh}% | Precipitation 24h: {precip} mm ({interp['precip_class']})",
        f"Wind: {ws} m/s from {interp['wind_dir_compass']} ({interp['wind_class']})",
        f"Pressure: {pres} hPa ({interp['pressure_class']}) | Cloud: {interp['cloud_class']}",
    ]
    if risk_flags:
        lines.append(f"RISK FLAGS: {', '.join(risk_flags)}")
    interp["synoptic"] = "\n".join(lines)
    return interp


HALLUCINATION_KW = ["tornado", "earthquake", "tsunami", "volcanic", "hurricane"]
SPECULATION_MARKERS = ["will continue for", "forecast shows", "is predicted to",
                       "over the next week", "in the coming days"]

def validate(draft, interp):
    issues = []
    dl = draft.lower()
    if interp["temp_c"] >= 35 and any(w in dl for w in ["cold","chilly","freezing"]):
        issues.append("Mentions cold but temperature is high")
    if interp["precip_mm"] < 1 and any(w in dl for w in ["heavy rain","flooding","downpour"]):
        issues.append("Mentions rain but precipitation is near zero")
    if interp["wind_ms"] < 5 and any(w in dl for w in ["storm","gale","destructive"]):
        issues.append("Mentions storm winds but wind is calm")
    for kw in HALLUCINATION_KW:
        if kw in dl:
            issues.append(f"Hallucination detected: {kw}")
    for m in SPECULATION_MARKERS:
        if m in dl:
            issues.append(f"Speculation: {m}")
    return len(issues) == 0, issues


def call_ollama(prompt, temperature=0.25):
    try:
        resp = requests.post(OLLAMA_URL, json={
            "model": OLLAMA_MODEL, "prompt": prompt,
            "stream": False, "options": {"temperature": temperature, "num_predict": 300}
        }, timeout=300)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except Exception as e:
        return f"[LLM unavailable: {e}]"


def generate_explanation(interp, max_retries=2):
    prompt_tmpl = (
        "You are a weather explanation assistant helping farmers and citizens "
        "understand current weather conditions. Based on the data below, write "
        "a clear 3-4 sentence explanation in simple English.\n\n"
        "Weather Data:\n{synoptic}\n\n"
        "RULES: Use simple language. Reference specific numbers. Explain practical "
        "impacts. Do NOT speculate about future. Do NOT use alarmist language.\n\n"
        "Explanation:"
    )
    retry_tmpl = (
        "Your previous explanation had issues: {issues}\n\n"
        "Weather Data:\n{synoptic}\n\n"
        "Write a corrected explanation following the same rules.\n\nCorrected:"
    )

    issues_text = None
    for attempt in range(max_retries):
        if issues_text:
            prompt = retry_tmpl.format(issues=issues_text, synoptic=interp["synoptic"])
        else:
            prompt = prompt_tmpl.format(synoptic=interp["synoptic"])

        draft = call_ollama(prompt)
        if not draft or draft.startswith("[LLM"):
            return draft or "Unable to generate explanation.", 0, False

        ok, issues = validate(draft, interp)
        if ok:
            return draft, attempt + 1, True
        issues_text = "; ".join(issues)

    fallback = generate_fallback(interp)
    return fallback, max_retries, False


def generate_fallback(interp):
    parts = [f"Weather for {interp['location']} on {interp['date']}:"]
    parts.append(f"Temperature is {interp['temp_c']}C ({interp['temp_class']}).")
    if interp["precip_mm"] >= 0.1:
        parts.append(f"Rainfall of {interp['precip_mm']} mm ({interp['precip_class']}).")
    else:
        parts.append("No significant rainfall.")
    parts.append(f"Wind: {interp['wind_ms']} m/s from {interp['wind_dir_compass']} ({interp['wind_class']}).")
    parts.append(f"Pressure: {interp['pressure_hpa']} hPa ({interp['pressure_class']}), {interp['cloud_class']} skies.")
    if interp["risk_flags"]:
        parts.append(f"Advisories: {', '.join(f.replace('_',' ').lower() for f in interp['risk_flags'])}.")
    return " ".join(parts)


# ═══════════════════════════════════════════════════════════
# DATA LOADING
# ═══════════════════════════════════════════════════════════
cases_df = None

def load_cases():
    global cases_df
    for p in [CASES_CSV, SAMPLE_CSV]:
        if p.exists():
            cases_df = pd.read_csv(p)
            return
    cases_df = pd.DataFrame()


def find_case(query):
    if cases_df is None or cases_df.empty:
        return None
    q = query.lower()
    for _, row in cases_df.iterrows():
        loc = str(row.get("location", "")).lower()
        scenario = str(row.get("scenario", "")).lower()
        if loc and loc in q:
            return row
        for word in scenario.split():
            if len(word) > 3 and word in q:
                return row
    return None


# ═══════════════════════════════════════════════════════════
# CONVERSATIONAL ROUTER
# ═══════════════════════════════════════════════════════════
GREETING_PATTERNS = ["hello", "hi", "hey", "good morning", "good evening", "help"]
CUSTOM_PATTERN = re.compile(
    r"temp(?:erature)?[:\s]*(\d+\.?\d*)", re.IGNORECASE
)

def route_message(user_msg, chat_state):
    msg = user_msg.strip()
    if not msg:
        return "Please type a weather question or location name.", chat_state

    msg_lower = msg.lower()

    if any(g in msg_lower for g in GREETING_PATTERNS):
        return (
            "Hello! I am the Weather Explanation Bot. I can help you understand "
            "weather conditions in plain English.\n\n"
            "You can:\n"
            "- Ask about a location: *What is the weather in Chennai?*\n"
            "- Ask about an event: *Tell me about the Kerala floods*\n"
            "- Enter custom data: *temp: 45, rain: 0, wind: 12, humidity: 15, "
            "pressure: 1008, cloud: 0.1*\n"
            "- Ask follow-up questions about the last explanation\n\n"
            "What would you like to know?"
        ), chat_state

    if "temp" in msg_lower and ":" in msg:
        return handle_custom_data(msg, chat_state)

    if chat_state.get("last_interp") and is_followup(msg_lower):
        return handle_followup(msg, chat_state)

    case = find_case(msg)
    if case is not None:
        return handle_case(case, chat_state)

    return handle_general_question(msg, chat_state)


def is_followup(msg):
    followup_cues = ["why", "what does", "explain", "more", "detail",
                     "risk", "safe", "travel", "should i", "is it",
                     "how bad", "how severe", "what about", "tell me more"]
    return any(cue in msg for cue in followup_cues)


def handle_case(case, chat_state):
    row_dict = case.to_dict()
    interp = interpret_data(row_dict)
    explanation, attempts, validated = generate_explanation(interp)

    chat_state["last_interp"] = interp
    chat_state["last_explanation"] = explanation

    status = "Validated" if validated else f"Fallback used after {attempts} attempts"
    location = interp["location"]
    date = interp["date"]
    flags = ", ".join(interp["risk_flags"]) if interp["risk_flags"] else "None"

    response = (
        f"**Weather Explanation for {location} ({date})**\n\n"
        f"{explanation}\n\n"
        f"---\n"
        f"*Risk flags: {flags} | Status: {status} | "
        f"Attempts: {attempts}*\n\n"
        f"Feel free to ask follow-up questions about this weather situation."
    )
    return response, chat_state


def handle_custom_data(msg, chat_state):
    values = {}
    for pair in re.findall(r"(\w+)\s*:\s*([\d.]+)", msg):
        values[pair[0].lower()] = float(pair[1])

    row = {
        "location": "Custom Location",
        "date": "User Input",
        "temperature_2m": values.get("temp", values.get("temperature", 30)),
        "dewpoint_2m": values.get("dewpoint", values.get("temp", 30) - 5),
        "relative_humidity": values.get("humidity", values.get("rh", 50)),
        "total_precipitation_24h": values.get("rain", values.get("precip", 0)),
        "wind_speed_10m": values.get("wind", values.get("ws", 5)),
        "wind_direction_10m": values.get("winddir", values.get("wd", 180)),
        "mean_sea_level_pressure": values.get("pressure", values.get("slp", 1013)),
        "total_cloud_cover": values.get("cloud", values.get("cc", 0.5)),
        "surface_solar_radiation": values.get("solar", values.get("sr", 400)),
    }

    interp = interpret_data(row)
    explanation, attempts, validated = generate_explanation(interp)

    chat_state["last_interp"] = interp
    chat_state["last_explanation"] = explanation

    status = "Validated" if validated else "Fallback"
    flags = ", ".join(interp["risk_flags"]) if interp["risk_flags"] else "None"

    response = (
        f"**Weather Analysis for Custom Data**\n\n"
        f"*Interpreted:* {interp['temp_class']} temperature, "
        f"{interp['precip_class']}, {interp['wind_class']} winds, "
        f"{interp['pressure_class']} pressure\n\n"
        f"{explanation}\n\n"
        f"---\n"
        f"*Risk flags: {flags} | Status: {status}*"
    )
    return response, chat_state


def handle_followup(msg, chat_state):
    interp = chat_state["last_interp"]
    prev_exp = chat_state["last_explanation"]

    prompt = (
        f"You are a helpful weather assistant. The user previously received this "
        f"weather explanation:\n\n{prev_exp}\n\n"
        f"The underlying data was:\n{interp['synoptic']}\n\n"
        f"The user now asks: {msg}\n\n"
        f"Answer in 2-3 clear sentences using the data. Be specific and practical. "
        f"Do not speculate beyond the data.\n\nAnswer:"
    )
    answer = call_ollama(prompt, temperature=0.3)
    return answer, chat_state


def handle_general_question(msg, chat_state):
    available = []
    if cases_df is not None and not cases_df.empty:
        for _, r in cases_df.iterrows():
            loc = r.get("location", "?")
            scn = r.get("scenario", "?")
            available.append(f"  - {loc}: {scn}")

    if available:
        case_list = "\n".join(available[:15])
        return (
            f"I did not find a direct match for your query. "
            f"Here are the weather cases I have data for:\n\n"
            f"{case_list}\n\n"
            f"Try asking about one of these locations or events, "
            f"or enter custom weather data like:\n"
            f"*temp: 38, rain: 50, wind: 15, humidity: 70, pressure: 1005, cloud: 0.8*"
        ), chat_state
    else:
        return (
            "I could not find matching weather data. You can enter custom data like:\n"
            "*temp: 38, rain: 50, wind: 15, humidity: 70, pressure: 1005, cloud: 0.8*"
        ), chat_state


# ═══════════════════════════════════════════════════════════
# GRADIO INTERFACE
# ═══════════════════════════════════════════════════════════
def create_gradio_app():
    import gradio as gr

    load_cases()

    def respond(message, history):
        state = {}
        if history:
            state["last_interp"] = getattr(respond, "_last_interp", None)
            state["last_explanation"] = getattr(respond, "_last_exp", None)

        response, new_state = route_message(message, state)
        respond._last_interp = new_state.get("last_interp")
        respond._last_exp = new_state.get("last_explanation")
        return response

    examples = [
        "Hello",
        "What is the weather in Chennai?",
        "Tell me about the Kerala floods",
        "What was the Delhi heat wave like?",
        "Is there any cyclone data?",
        "temp: 45, rain: 0, wind: 12, humidity: 15, pressure: 1008, cloud: 0.1",
        "temp: 5, rain: 0, wind: 1, humidity: 96, pressure: 1026, cloud: 0.95",
        "temp: 28, rain: 150, wind: 20, humidity: 95, pressure: 1001, cloud: 1.0",
    ]

    demo = gr.ChatInterface(
        fn=respond,
        title="Weather Explanation Bot",
        description=(
            "Ask about weather conditions in plain English. "
            "I use a multi-agent AI pipeline to interpret meteorological data "
            "and generate validated explanations.\n\n"
            "Try asking about a location, a weather event, or enter custom data."
        ),
        examples=examples,
        cache_examples=False,
    )
    return demo


# ═══════════════════════════════════════════════════════════
# TERMINAL FALLBACK (no Gradio)
# ═══════════════════════════════════════════════════════════
def run_terminal():
    load_cases()
    print("=" * 60)
    print("  WEATHER EXPLANATION BOT (Terminal Mode)")
    print("  Type 'quit' to exit")
    print("=" * 60)
    state = {}
    while True:
        user_input = input("\nYou: ").strip()
        if user_input.lower() in ("quit", "exit", "q"):
            print("Goodbye!")
            break
        response, state = route_message(user_input, state)
        print(f"\nBot: {response}")


if __name__ == "__main__":
    try:
        import gradio
        print("Starting Weather Explanation Bot with Gradio...")
        app = create_gradio_app()
        print("Launching on http://127.0.0.1:7860")
        app.launch(share=False, inbrowser=True)
    except ImportError:
        print("Gradio not installed. Running in terminal mode.")
        print("Install with: pip install gradio")
        run_terminal()
    except Exception as e:
        print(f"Gradio failed: {e}")
        print("Falling back to terminal mode...")
        run_terminal()
