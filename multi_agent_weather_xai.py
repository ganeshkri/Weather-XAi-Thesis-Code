"""
Multi-Agent Explainable AI (XAI) System for Weather Prediction
Orchestrator: Llama 3.2 (3B) via Ollama
Agent 1: Data Interpretation (Pure Python — IMD thresholds)
Agent 2: Reasoning & Narrative Generation (Llama 3.2)
Agent 3: Validation — Accuracy Guard (Rule-based)
Fallback: Rule-Based Template Generator
Data Sources: ERA5 / IMD / GFS — 200 historical Indian weather case studies
"""

import os
import re
import json
import time
import logging
import argparse
import requests
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("weather_pipeline_run.log", mode="a"),
    ],
)
log = logging.getLogger(__name__)

# ─── Config ───
OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3.2:3b"  # Use "llama3.1:8b" if your system supports it
CONFIDENCE_THRESHOLD = 0.70
MAX_VALIDATION_RETRIES = 3

DATA_DIR = Path(__file__).parent
CASES_CSV = DATA_DIR / "weather_historical_cases.csv"
INPUT_CSV = DATA_DIR / "weather_sample_data.csv"
OUTPUT_CSV = DATA_DIR / "weather_xai_output.csv"
METRICS_FILE = DATA_DIR / "weather_evaluation_metrics.json"

# ═══════════════════════════════════════════════════════════════
# METEOROLOGICAL THRESHOLDS (IMD Standards)
# ═══════════════════════════════════════════════════════════════
RAINFALL_THRESHOLDS = {
    "no_rain": 0.1,
    "light": 7.5,
    "moderate": 35.5,
    "heavy": 64.4,
    "very_heavy": 115.5,
    "extremely_heavy": 204.4,
}

TEMP_THRESHOLDS = {
    "severe_cold": 4.0,
    "cold_wave": 10.0,
    "cool": 20.0,
    "normal_max": 35.0,
    "hot": 40.0,
    "extreme_heat": 45.0,
}

WIND_THRESHOLDS = {
    "calm": 2.0,
    "light": 5.0,
    "moderate": 10.0,
    "strong": 17.0,
    "gale": 25.0,
    "storm": 33.0,
}

PRESSURE_THRESHOLDS = {
    "cyclonic": 995.0,
    "very_low": 1000.0,
    "low": 1005.0,
    "normal_high": 1018.0,
    "high": 1025.0,
}

COMPASS_DIRS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
                "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]


# ═══════════════════════════════════════════════════════════════
# OLLAMA HELPER
# ═══════════════════════════════════════════════════════════════
def call_ollama(prompt: str, max_retries: int = 3, temperature: float = 0.25) -> str:
    payload = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 350},
    }
    for attempt in range(max_retries):
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
        except Exception as e:
            log.warning(f"Ollama call failed (attempt {attempt+1}): {e}")
            time.sleep(2 ** attempt)
    return ""


# ═══════════════════════════════════════════════════════════════
# AGENT 1: Data Interpretation Agent (Pure Python)
# ═══════════════════════════════════════════════════════════════
def classify_rainfall(mm):
    if mm < RAINFALL_THRESHOLDS["no_rain"]:
        return "no rainfall"
    elif mm <= RAINFALL_THRESHOLDS["light"]:
        return "light rainfall"
    elif mm <= RAINFALL_THRESHOLDS["moderate"]:
        return "moderate rainfall"
    elif mm <= RAINFALL_THRESHOLDS["heavy"]:
        return "heavy rainfall"
    elif mm <= RAINFALL_THRESHOLDS["very_heavy"]:
        return "very heavy rainfall"
    return "extremely heavy rainfall"


def classify_temperature(deg_c):
    if deg_c < TEMP_THRESHOLDS["severe_cold"]:
        return "severe cold wave"
    elif deg_c < TEMP_THRESHOLDS["cold_wave"]:
        return "cold wave"
    elif deg_c < TEMP_THRESHOLDS["cool"]:
        return "cool"
    elif deg_c <= TEMP_THRESHOLDS["normal_max"]:
        return "normal"
    elif deg_c <= TEMP_THRESHOLDS["hot"]:
        return "hot"
    elif deg_c <= TEMP_THRESHOLDS["extreme_heat"]:
        return "heat wave"
    return "extreme heat wave"


def classify_wind(ms):
    if ms < WIND_THRESHOLDS["calm"]:
        return "calm"
    elif ms < WIND_THRESHOLDS["light"]:
        return "light"
    elif ms < WIND_THRESHOLDS["moderate"]:
        return "moderate"
    elif ms < WIND_THRESHOLDS["strong"]:
        return "strong"
    elif ms < WIND_THRESHOLDS["gale"]:
        return "gale-force"
    return "storm-force"


def classify_pressure(hpa):
    if hpa < PRESSURE_THRESHOLDS["cyclonic"]:
        return "very low (cyclonic)"
    elif hpa < PRESSURE_THRESHOLDS["very_low"]:
        return "very low"
    elif hpa < PRESSURE_THRESHOLDS["low"]:
        return "low"
    elif hpa < PRESSURE_THRESHOLDS["normal_high"]:
        return "normal"
    elif hpa < PRESSURE_THRESHOLDS["high"]:
        return "high"
    return "very high"


def classify_humidity(rh):
    if rh < 30:
        return "very dry"
    elif rh < 60:
        return "moderate"
    elif rh < 80:
        return "humid"
    elif rh < 90:
        return "very humid"
    return "saturated"


def classify_cloud(fraction):
    if fraction < 0.15:
        return "clear"
    elif fraction < 0.40:
        return "mostly clear"
    elif fraction < 0.70:
        return "partly cloudy"
    elif fraction < 0.90:
        return "mostly cloudy"
    return "overcast"


def degrees_to_compass(deg):
    idx = round(deg / 22.5) % 16
    return COMPASS_DIRS[idx]


def compute_heat_index(temp_c, rh):
    """Simplified Rothfusz regression for heat index."""
    if temp_c < 27 or rh < 40:
        return temp_c
    t = temp_c * 9 / 5 + 32
    hi = (-42.379 + 2.04901523 * t + 10.14333127 * rh
           - 0.22475541 * t * rh - 0.00683783 * t**2
           - 0.05481717 * rh**2 + 0.00122874 * t**2 * rh
           + 0.00085282 * t * rh**2 - 0.00000199 * t**2 * rh**2)
    return round((hi - 32) * 5 / 9, 1)


def agent1_interpret(row: dict) -> dict:
    """Agent 1: Analyze raw numerical data and produce a structured synoptic description."""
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
        "location": row["location"],
        "date": row["date"],
        "temp_c": temp,
        "temp_class": classify_temperature(temp),
        "dewpoint_c": dp,
        "dewpoint_depression": round(temp - dp, 1),
        "rh_pct": rh,
        "rh_class": classify_humidity(rh),
        "precip_mm": precip,
        "precip_class": classify_rainfall(precip),
        "wind_ms": ws,
        "wind_class": classify_wind(ws),
        "wind_dir_deg": wd,
        "wind_dir_compass": degrees_to_compass(wd),
        "pressure_hpa": pres,
        "pressure_class": classify_pressure(pres),
        "cloud_frac": cc,
        "cloud_class": classify_cloud(cc),
        "solar_wm2": sr,
        "heat_index_c": compute_heat_index(temp, rh),
    }

    # Risk flags
    risk_flags = []
    if temp >= 40 and rh < 30:
        risk_flags.append("HEAT_WAVE")
    if temp < TEMP_THRESHOLDS["cold_wave"] and ws >= 10:
        risk_flags.append("WIND_CHILL")
    if temp < TEMP_THRESHOLDS["severe_cold"]:
        risk_flags.append("SEVERE_COLD")
    if precip >= RAINFALL_THRESHOLDS["heavy"] and ws >= WIND_THRESHOLDS["strong"]:
        risk_flags.append("SEVERE_WEATHER")
    if pres < PRESSURE_THRESHOLDS["very_low"] and ws >= 20:
        risk_flags.append("CYCLONE_RISK")
    if rh >= 95 and ws < 3 and temp < 15:
        risk_flags.append("DENSE_FOG")
    if precip >= RAINFALL_THRESHOLDS["very_heavy"]:
        risk_flags.append("FLOOD_RISK")
    if ws >= WIND_THRESHOLDS["storm"]:
        risk_flags.append("DESTRUCTIVE_WIND")

    interp["risk_flags"] = risk_flags

    synoptic_lines = [
        f"Location: {row['location']} | Date: {row['date']}",
        f"Temperature: {temp}°C ({interp['temp_class']}) | Dewpoint: {dp}°C | Depression: {interp['dewpoint_depression']}°C",
        f"Relative Humidity: {rh}% ({interp['rh_class']})",
        f"Precipitation (24h): {precip} mm ({interp['precip_class']})",
        f"Wind: {ws} m/s from {interp['wind_dir_compass']} ({interp['wind_class']})",
        f"Sea-Level Pressure: {pres} hPa ({interp['pressure_class']})",
        f"Cloud Cover: {cc*100:.0f}% ({interp['cloud_class']}) | Solar Radiation: {sr} W/m²",
    ]
    if temp >= 27 and rh >= 40:
        synoptic_lines.append(f"Heat Index: {interp['heat_index_c']}°C")
    if risk_flags:
        synoptic_lines.append(f"RISK FLAGS: {', '.join(risk_flags)}")

    interp["synoptic_description"] = "\n".join(synoptic_lines)
    return interp


# ═══════════════════════════════════════════════════════════════
# AGENT 2: Reasoning Agent (Llama via Ollama)
# ═══════════════════════════════════════════════════════════════
AGENT2_PROMPT = """You are a meteorological explanation agent. Based on the weather data below, generate a clear 3-4 sentence weather narrative in plain English for farmers and citizens.

Weather Data:
{synoptic}

RULES:
1. Use simple, everyday English that non-experts can understand.
2. MUST reference specific numerical values from the data (e.g., exact temperature, rainfall amount, wind speed).
3. Explain practical implications (e.g., "carry an umbrella", "avoid outdoor work", "expect foggy roads").
4. Do NOT speculate beyond what the data shows — describe current conditions only.
5. Do NOT use alarmist language. Be factual and calm.
6. Keep vocabulary close to the data terminology provided above.

Weather Narrative:"""

AGENT2_PROMPT_RETRY = """You are a meteorological explanation agent. Your previous narrative had issues:
{issues}

Based on the weather data below, generate a CORRECTED 3-4 sentence narrative. Fix the identified problems while keeping it simple and factual.

Weather Data:
{synoptic}

RULES:
1. Reference specific numbers from the data.
2. Do NOT contradict the data values.
3. Do NOT mention weather phenomena not supported by the data.
4. Do NOT speculate or predict future conditions.
5. Use calm, factual language.

Corrected Narrative:"""


def agent2_reasoning(synoptic: str, retry_issues: str = None) -> str:
    if retry_issues:
        prompt = AGENT2_PROMPT_RETRY.format(synoptic=synoptic, issues=retry_issues)
    else:
        prompt = AGENT2_PROMPT.format(synoptic=synoptic)
    return call_ollama(prompt)


# ═══════════════════════════════════════════════════════════════
# RULE-BASED FALLBACK TEMPLATES
# ═══════════════════════════════════════════════════════════════
def generate_fallback_template(interp: dict) -> str:
    """Generate a safe rule-based narrative when LLM validation fails."""
    parts = [f"Weather report for {interp['location']} on {interp['date']}:"]

    parts.append(
        f"The temperature is {interp['temp_c']}°C, classified as {interp['temp_class']}."
    )

    if interp["precip_mm"] >= 0.1:
        parts.append(
            f"Rainfall of {interp['precip_mm']} mm ({interp['precip_class']}) "
            f"has been recorded in the last 24 hours."
        )
    else:
        parts.append("No significant rainfall has been recorded.")

    parts.append(
        f"Winds are {interp['wind_class']} at {interp['wind_ms']} m/s "
        f"from the {interp['wind_dir_compass']}."
    )

    parts.append(
        f"Atmospheric pressure is {interp['pressure_hpa']} hPa ({interp['pressure_class']}) "
        f"with {interp['cloud_class']} skies."
    )

    if interp["risk_flags"]:
        advisories = [f.replace("_", " ").lower() for f in interp["risk_flags"]]
        parts.append(f"Advisory: {', '.join(advisories)}.")

    return " ".join(parts)


# ═══════════════════════════════════════════════════════════════
# AGENT 3: Validation Agent (Accuracy Guard)
# ═══════════════════════════════════════════════════════════════
CONTRADICTION_RULES = [
    # (condition_fn, keyword_check, issue_message)
    # Temperature contradictions
    lambda i, d: (i["temp_c"] >= 35 and _has_any(d, ["cold", "chilly", "freezing", "frost"]),
                  f"Temp is {i['temp_c']}°C but narrative mentions cold/freezing"),
    lambda i, d: (i["temp_c"] < 15 and _has_any(d, ["hot", "heat wave", "scorching", "sweltering"]),
                  f"Temp is {i['temp_c']}°C but narrative mentions hot/heat wave"),
    # Rainfall contradictions
    lambda i, d: (i["precip_mm"] < 1 and _has_any(d, ["heavy rain", "flooding", "downpour", "waterlogging", "torrential"]),
                  f"Precip is {i['precip_mm']}mm but narrative mentions heavy rain/flooding"),
    lambda i, d: (i["precip_mm"] > 30 and _has_any(d, ["no rain", "dry conditions", "clear and sunny"]),
                  f"Precip is {i['precip_mm']}mm but narrative says dry/no rain"),
    # Wind contradictions
    lambda i, d: (i["wind_ms"] < 5 and _has_any(d, ["storm-force", "gale", "destructive wind", "violent"]),
                  f"Wind is {i['wind_ms']}m/s but narrative mentions storm/gale"),
    lambda i, d: (i["wind_ms"] > 20 and _has_any(d, ["calm wind", "gentle breeze", "light wind"]),
                  f"Wind is {i['wind_ms']}m/s but narrative says calm/gentle"),
    # Pressure contradictions
    lambda i, d: (i["pressure_hpa"] > 1015 and _has_any(d, ["cyclone", "cyclonic", "deep depression"]),
                  f"Pressure is {i['pressure_hpa']}hPa but narrative mentions cyclone"),
]

HALLUCINATION_KEYWORDS = [
    ("tornado", "Tornado is not supported by this data"),
    ("earthquake", "Earthquake is unrelated to weather data"),
    ("tsunami", "Tsunami is unrelated to weather data"),
    ("volcanic", "Volcanic activity is unrelated to weather data"),
    ("hurricane", "Use 'cyclone' for Indian Ocean systems, not hurricane"),
]

SPECULATION_MARKERS = [
    "will continue for", "forecast shows", "is predicted to",
    "over the next week", "in the coming days",
]


def _has_any(text: str, keywords: list) -> bool:
    text_lower = text.lower()
    return any(kw in text_lower for kw in keywords)


def agent3_validate(draft: str, interp: dict) -> tuple:
    """Agent 3: Validate narrative against data. Returns (is_valid, issues_list)."""
    issues = []

    for rule_fn in CONTRADICTION_RULES:
        result = rule_fn(interp, draft)
        if result[0]:
            issues.append(f"CONTRADICTION: {result[1]}")

    for keyword, msg in HALLUCINATION_KEYWORDS:
        if keyword in draft.lower():
            issues.append(f"HALLUCINATION: {msg}")

    for marker in SPECULATION_MARKERS:
        if marker in draft.lower():
            issues.append(f"SPECULATION: Found '{marker}' — only describe current data")

    if "snow" in draft.lower() and interp["temp_c"] > 5:
        issues.append(f"HALLUCINATION: Mentions snow but temp is {interp['temp_c']}°C")

    is_valid = len(issues) == 0
    return is_valid, issues


# ═══════════════════════════════════════════════════════════════
# ORCHESTRATOR
# ═══════════════════════════════════════════════════════════════
def orchestrate_row(row: dict, row_num: int) -> dict:
    """Full orchestration: Agent1 -> Agent2 -> Agent3 -> retry/fallback."""
    record = {
        "row_id": row_num,
        "date": row["date"],
        "location": row["location"],
        "scenario": row.get("scenario", ""),
        "synoptic_description": "",
        "generated_narrative": "",
        "reference_explanation": row.get("reference_explanation", ""),
        "validation_passed": False,
        "validation_issues": "",
        "attempts": 0,
        "fallback_used": False,
        "risk_flags": "",
        "orchestrator_model": OLLAMA_MODEL,
    }

    # Agent 1
    interp = agent1_interpret(row)
    record["synoptic_description"] = interp["synoptic_description"]
    record["risk_flags"] = ", ".join(interp["risk_flags"]) if interp["risk_flags"] else "None"

    retry_issues = None

    for attempt in range(1, MAX_VALIDATION_RETRIES + 1):
        record["attempts"] = attempt

        # Agent 2
        draft = agent2_reasoning(interp["synoptic_description"], retry_issues)
        if not draft:
            log.warning(f"  Row {row_num}: Agent 2 returned empty on attempt {attempt}")
            continue

        # Agent 3
        is_valid, issues = agent3_validate(draft, interp)

        if is_valid:
            record["generated_narrative"] = draft
            record["validation_passed"] = True
            record["validation_issues"] = ""
            return record

        log.warning(f"  Row {row_num}: Validation failed (attempt {attempt}): {issues}")
        retry_issues = "\n".join(issues)

    # Fallback
    log.info(f"  Row {row_num}: Using rule-based fallback template")
    record["generated_narrative"] = generate_fallback_template(interp)
    record["validation_passed"] = True
    record["fallback_used"] = True
    record["validation_issues"] = retry_issues or ""
    return record


# ═══════════════════════════════════════════════════════════════
# PIPELINE RUNNER
# ═══════════════════════════════════════════════════════════════
def run_pipeline(start_row: int = 0, max_rows: int = None):
    csv_path = CASES_CSV if CASES_CSV.exists() else INPUT_CSV
    log.info(f"Loading data from {csv_path}")
    df = pd.read_csv(csv_path)
    log.info(f"Dataset: {len(df)} rows, columns: {list(df.columns)}")

    if max_rows:
        df = df.iloc[start_row : start_row + max_rows]
    else:
        df = df.iloc[start_row:]

    log.info(f"Processing rows {start_row} to {start_row + len(df) - 1}")

    results = []
    for idx, (_, row) in enumerate(df.iterrows()):
        row_num = start_row + idx + 1
        row_dict = row.to_dict()

        log.info(f"[{row_num}/{start_row + len(df)}] {row_dict['location']} — {row_dict['date']} ({row_dict.get('scenario', '')})")
        t0 = time.time()
        record = orchestrate_row(row_dict, row_num)
        elapsed = time.time() - t0

        status = "PASS" if record["validation_passed"] else "FAIL"
        fb = " [FALLBACK]" if record["fallback_used"] else ""
        log.info(f"  -> {status}{fb} in {record['attempts']} attempt(s) [{elapsed:.1f}s]")
        results.append(record)

        if (idx + 1) % 5 == 0:
            save_results(results)
            log.info(f"  Checkpoint saved ({idx+1} rows).")

    save_results(results)
    log.info(f"Pipeline complete. {len(results)} rows processed.")

    compute_metrics(results)
    return results


def save_results(results: list):
    fieldnames = [
        "row_id", "date", "location", "scenario", "synoptic_description",
        "generated_narrative", "reference_explanation", "validation_passed",
        "validation_issues", "attempts", "fallback_used", "risk_flags",
        "orchestrator_model",
    ]
    pd.DataFrame(results).to_csv(OUTPUT_CSV, index=False, columns=fieldnames)


# ═══════════════════════════════════════════════════════════════
# EVALUATION METRICS
# ═══════════════════════════════════════════════════════════════
def compute_metrics(results: list):
    from rouge_score import rouge_scorer
    import nltk
    try:
        nltk.data.find("tokenizers/punkt_tab")
    except LookupError:
        nltk.download("punkt_tab", quiet=True)
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

    df = pd.DataFrame(results)
    df = df[df["reference_explanation"].str.len() > 10].copy()

    if len(df) == 0:
        log.warning("No valid results with reference explanations for evaluation.")
        return

    log.info(f"\n{'='*60}")
    log.info(f"EVALUATION METRICS ({len(df)} rows)")
    log.info(f"{'='*60}")

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    smooth = SmoothingFunction().method1

    rouge_scores = {"rouge1": [], "rouge2": [], "rougeL": []}
    bleu_scores = []
    fidelity_pass = 0
    hallucination_count = 0

    stop_words = {"the", "a", "an", "is", "are", "was", "were", "be", "been",
                  "being", "have", "has", "had", "do", "does", "did", "will",
                  "would", "could", "should", "may", "might", "shall", "can",
                  "to", "of", "in", "for", "on", "with", "at", "by", "from",
                  "as", "into", "through", "during", "before", "after", "that",
                  "this", "these", "those", "it", "its", "and", "or", "but",
                  "not", "no", "nor", "so", "if", "than", "too", "very", "just",
                  "about", "above", "also", "because", "such", "which", "who",
                  "whom", "what", "when", "where", "how", "all", "each", "both",
                  "more", "most", "other", "some", "any", "only", "own", "same"}

    for _, row in df.iterrows():
        ref = str(row["reference_explanation"])
        hyp = str(row["generated_narrative"])
        synoptic = str(row["synoptic_description"])

        # ROUGE: generated narrative vs expert reference
        scores = scorer.score(ref, hyp)
        for k in rouge_scores:
            rouge_scores[k].append(scores[k].fmeasure)

        # BLEU: generated narrative vs expert reference
        ref_tokens = ref.lower().split()
        hyp_tokens = hyp.lower().split()
        bleu = sentence_bleu([ref_tokens], hyp_tokens, smoothing_function=smooth)
        bleu_scores.append(bleu)

        # Data Fidelity: check validation_passed
        if row["validation_passed"]:
            fidelity_pass += 1

        # Hallucination: content-word novelty vs source (synoptic + reference)
        source_words = set(ref.lower().split()) | set(synoptic.lower().split())
        hyp_words = set(hyp.lower().split())
        content_hyp = hyp_words - stop_words
        content_src = source_words - stop_words
        if len(content_hyp) > 0:
            novel_ratio = len(content_hyp - content_src) / len(content_hyp)
        else:
            novel_ratio = 0.0
        if novel_ratio > 0.55:
            hallucination_count += 1

    avg_rouge = {k: np.mean(v) for k, v in rouge_scores.items()}
    avg_bleu = np.mean(bleu_scores)
    fidelity_rate = fidelity_pass / len(df)
    hallucination_rate = hallucination_count / len(df)
    fallback_count = len(df[df["fallback_used"] == True])

    log.info(f"ROUGE-1:            {avg_rouge['rouge1']:.4f}")
    log.info(f"ROUGE-2:            {avg_rouge['rouge2']:.4f}")
    log.info(f"ROUGE-L:            {avg_rouge['rougeL']:.4f}")
    log.info(f"Avg BLEU:           {avg_bleu:.4f}")
    log.info(f"Data Fidelity:      {fidelity_rate:.4f} ({fidelity_pass}/{len(df)})")
    log.info(f"Hallucination Rate: {hallucination_rate:.4f} ({hallucination_count}/{len(df)})")
    log.info(f"Fallback Used:      {fallback_count}/{len(df)}")

    metrics = {
        "total_rows": len(results),
        "evaluated_rows": len(df),
        "rouge1": round(avg_rouge["rouge1"], 4),
        "rouge2": round(avg_rouge["rouge2"], 4),
        "rougeL": round(avg_rouge["rougeL"], 4),
        "avg_bleu": round(avg_bleu, 4),
        "data_fidelity_rate": round(fidelity_rate, 4),
        "hallucination_rate": round(hallucination_rate, 4),
        "hallucination_count": hallucination_count,
        "fallback_count": fallback_count,
        "validation_pass_rate": round(fidelity_rate, 4),
        "orchestrator_model": OLLAMA_MODEL,
        "max_retries": MAX_VALIDATION_RETRIES,
        "timestamp": datetime.now().isoformat(),
    }

    with open(METRICS_FILE, "w") as f:
        json.dump(metrics, f, indent=2)
    log.info(f"Metrics saved to {METRICS_FILE}")

    return metrics


# ═══════════════════════════════════════════════════════════════
# CLI 
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-Agent Weather XAI Pipeline")
    parser.add_argument("--start", type=int, default=0, help="Start row index")
    parser.add_argument("--max-rows", type=int, default=None, help="Max rows to process")
    parser.add_argument("--sample", type=int, default=None, help="Quick test: process N rows")
    args = parser.parse_args()

    max_rows = args.sample or args.max_rows
    log.info("=" * 60)
    log.info("Multi-Agent Explainable AI — Weather Prediction System")
    log.info(f"Orchestrator: {OLLAMA_MODEL}")
    log.info(f"Max validation retries: {MAX_VALIDATION_RETRIES}")
    log.info("=" * 60)

    run_pipeline(start_row=args.start, max_rows=max_rows)
