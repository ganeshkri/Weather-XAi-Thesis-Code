"""
Weather XAI — Baselines & Comparison Framework
================================================
Implements 3 systems on the same historical case studies:
  1. Rule-Based Template (direct threshold-to-text mapping)
  2. Single-LLM (one Llama call, no agents)
  3. Multi-Agent (Agent1: Interpret + Agent2: Reason + Agent3: Validate)

Also tests alternative LLM configurations for thesis comparison.
"""

import os, re, json, time, logging, requests
import pandas as pd
import numpy as np
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(), logging.FileHandler("weather_comparison_run.log", mode="a")],
)
log = logging.getLogger(__name__)

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL_PRIMARY = "llama3.2:3b"
OLLAMA_MODEL_ALT = "llama3.2:1b"

DATA_DIR = Path(__file__).parent
CASES_CSV = DATA_DIR / "weather_historical_cases.csv"
OUTPUT_DIR = DATA_DIR / "comparison_results"
OUTPUT_DIR.mkdir(exist_ok=True)

# ═══════════════════════════════════════════════════════════════
# METEOROLOGICAL THRESHOLDS (IMD)
# ═══════════════════════════════════════════════════════════════
COMPASS = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"]

def classify_rain(mm):
    if mm < 0.1: return "no rainfall"
    if mm <= 7.5: return "light"
    if mm <= 35.5: return "moderate"
    if mm <= 64.4: return "heavy"
    if mm <= 115.5: return "very heavy"
    return "extremely heavy"

def classify_temp(c):
    if c < 4: return "severe cold wave"
    if c < 10: return "cold wave"
    if c < 20: return "cool"
    if c <= 35: return "normal"
    if c <= 40: return "hot"
    if c <= 45: return "heat wave"
    return "extreme heat wave"

def classify_wind(ms):
    if ms < 2: return "calm"
    if ms < 5: return "light"
    if ms < 10: return "moderate"
    if ms < 17: return "strong"
    if ms < 25: return "gale-force"
    return "storm-force"

def classify_pressure(hpa):
    if hpa < 995: return "very low (cyclonic)"
    if hpa < 1000: return "very low"
    if hpa < 1005: return "low"
    if hpa < 1018: return "normal"
    if hpa < 1025: return "high"
    return "very high"

def classify_humidity(rh):
    if rh < 30: return "very dry"
    if rh < 60: return "moderate"
    if rh < 80: return "humid"
    if rh < 90: return "very humid"
    return "saturated"

def classify_cloud(f):
    if f < 0.15: return "clear"
    if f < 0.4: return "mostly clear"
    if f < 0.7: return "partly cloudy"
    if f < 0.9: return "mostly cloudy"
    return "overcast"

def deg_compass(d): return COMPASS[round(d / 22.5) % 16]


def interpret_case(row):
    """Agent 1 logic: raw data -> structured interpretation."""
    t = float(row["temperature_2m"]); dp = float(row["dewpoint_2m"])
    rh = float(row["relative_humidity"]); pr = float(row["total_precipitation_24h"])
    ws = float(row["wind_speed_10m"]); wd = float(row["wind_direction_10m"])
    p = float(row["mean_sea_level_pressure"]); cc = float(row["total_cloud_cover"])
    sr = float(row["surface_solar_radiation"])

    interp = {
        "location": row["location"], "date": row["date"],
        "event_type": row.get("event_type", ""), "event_name": row.get("event_name", ""),
        "temp_c": t, "temp_class": classify_temp(t),
        "dewpoint_c": dp, "dp_depression": round(t - dp, 1),
        "rh_pct": rh, "rh_class": classify_humidity(rh),
        "precip_mm": pr, "precip_class": classify_rain(pr),
        "wind_ms": ws, "wind_class": classify_wind(ws), "wind_dir": deg_compass(wd),
        "pressure_hpa": p, "pressure_class": classify_pressure(p),
        "cloud_frac": cc, "cloud_class": classify_cloud(cc), "solar_wm2": sr,
    }

    flags = []
    if t >= 40 and rh < 30: flags.append("HEAT_WAVE")
    if t < 4: flags.append("SEVERE_COLD")
    if t < 10 and ws >= 10: flags.append("WIND_CHILL")
    if pr >= 64.4 and ws >= 17: flags.append("SEVERE_WEATHER")
    if p < 1000 and ws >= 20: flags.append("CYCLONE_RISK")
    if rh >= 95 and ws < 3 and t < 15: flags.append("DENSE_FOG")
    if pr >= 115.5: flags.append("FLOOD_RISK")
    if ws >= 33: flags.append("DESTRUCTIVE_WIND")
    interp["risk_flags"] = flags

    lines = [
        f"Location: {row['location']} | Date: {row['date']} | Event: {row.get('event_name','')}",
        f"Temperature: {t}°C ({interp['temp_class']}) | Dewpoint: {dp}°C | Depression: {interp['dp_depression']}°C",
        f"Humidity: {rh}% ({interp['rh_class']})",
        f"Precipitation (24h): {pr} mm ({interp['precip_class']})",
        f"Wind: {ws} m/s from {interp['wind_dir']} ({interp['wind_class']})",
        f"Pressure: {p} hPa ({interp['pressure_class']})",
        f"Cloud: {cc*100:.0f}% ({interp['cloud_class']}) | Solar: {sr} W/m²",
    ]
    if flags: lines.append(f"RISK FLAGS: {', '.join(flags)}")
    interp["synoptic"] = "\n".join(lines)
    return interp


def call_ollama(prompt, model=None, max_retries=3, temperature=0.25):
    m = model or OLLAMA_MODEL_PRIMARY
    payload = {"model": m, "prompt": prompt, "stream": False,
               "options": {"temperature": temperature, "num_predict": 400}}
    for attempt in range(max_retries):
        try:
            resp = requests.post(OLLAMA_URL, json=payload, timeout=120)
            resp.raise_for_status()
            return resp.json().get("response", "").strip()
        except Exception as e:
            log.warning(f"Ollama ({m}) attempt {attempt+1}: {e}")
            time.sleep(2 ** attempt)
    return ""


# ═══════════════════════════════════════════════════════════════
# SYSTEM 1: Rule-Based Template (Standalone Baseline)
# ═══════════════════════════════════════════════════════════════
def run_rule_based(cases_df):
    results = []
    for _, row in cases_df.iterrows():
        interp = interpret_case(row)
        parts = [f"Weather conditions for {interp['location']} on {interp['date']}:"]
        parts.append(f"Temperature is {interp['temp_c']}°C ({interp['temp_class']}).")

        if interp["precip_mm"] >= 0.1:
            parts.append(f"Rainfall of {interp['precip_mm']} mm ({interp['precip_class']}) recorded in the past 24 hours.")
        else:
            parts.append("No significant rainfall recorded.")

        parts.append(f"Winds are {interp['wind_class']} at {interp['wind_ms']} m/s from the {interp['wind_dir']}.")
        parts.append(f"Pressure is {interp['pressure_hpa']} hPa ({interp['pressure_class']}) with {interp['cloud_class']} skies.")

        if interp["risk_flags"]:
            parts.append(f"Advisory: {', '.join(f.replace('_',' ').lower() for f in interp['risk_flags'])}.")

        results.append({
            "case_id": row["case_id"], "event_name": row["event_name"],
            "location": row["location"], "date": row["date"],
            "synoptic": interp["synoptic"],
            "generated_explanation": " ".join(parts),
            "reference_explanation": row.get("reference_explanation", ""),
            "system": "Rule-Based",
            "model": "N/A", "attempts": 1, "fallback": False,
        })
    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════
# SYSTEM 2: Single-LLM Baseline
# ═══════════════════════════════════════════════════════════════
SINGLE_LLM_PROMPT = """You are a weather explanation assistant. Based on the following weather data, generate a clear 3-4 sentence explanation in plain English for non-expert users.

Weather Data:
{synoptic}

RULES:
1. Use simple language. Reference specific numbers from the data.
2. Explain practical impacts (safety, travel, agriculture).
3. Do NOT speculate beyond the data. Describe current conditions only.
4. Do NOT use alarmist language.

Weather Explanation:"""


def run_single_llm(cases_df, model=None):
    m = model or OLLAMA_MODEL_PRIMARY
    results = []
    for idx, (_, row) in enumerate(cases_df.iterrows()):
        interp = interpret_case(row)
        log.info(f"  Single-LLM ({m}): case {row['case_id']} — {row['event_name']}")
        prompt = SINGLE_LLM_PROMPT.format(synoptic=interp["synoptic"])
        explanation = call_ollama(prompt, model=m)
        if not explanation:
            explanation = "[LLM returned empty response]"

        results.append({
            "case_id": row["case_id"], "event_name": row["event_name"],
            "location": row["location"], "date": row["date"],
            "synoptic": interp["synoptic"],
            "generated_explanation": explanation,
            "reference_explanation": row.get("reference_explanation", ""),
            "system": f"Single-LLM ({m})",
            "model": m, "attempts": 1, "fallback": False,
        })
    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════
# SYSTEM 3: Multi-Agent Pipeline
# ═══════════════════════════════════════════════════════════════
AGENT2_PROMPT = """You are a meteorological narrative agent. Based on the weather data interpretation below, generate a clear 3-4 sentence weather explanation in plain English for farmers and citizens.

Weather Data:
{synoptic}

RULES:
1. Use simple, everyday English. Reference specific numerical values.
2. Explain practical implications for safety, travel, or agriculture.
3. Do NOT speculate beyond data. Describe current conditions only.
4. Do NOT use alarmist language. Be factual and calm.
5. Keep vocabulary close to the data terminology.

Weather Narrative:"""

AGENT2_RETRY_PROMPT = """Your previous explanation had issues:
{issues}

Based on the weather data, generate a CORRECTED explanation. Fix the problems.

Weather Data:
{synoptic}

Corrected Narrative:"""

HALLUCINATION_KEYWORDS = ["tornado", "earthquake", "tsunami", "volcanic", "hurricane"]
SPECULATION_MARKERS = ["will continue for", "forecast shows", "is predicted to", "over the next week"]


def _has_any(text, kws):
    t = text.lower()
    return any(k in t for k in kws)


def validate_explanation(draft, interp):
    issues = []
    t, pr, ws, p = interp["temp_c"], interp["precip_mm"], interp["wind_ms"], interp["pressure_hpa"]

    if t >= 35 and _has_any(draft, ["cold", "chilly", "freezing", "frost"]):
        issues.append(f"Temp={t}°C but mentions cold")
    if t < 15 and _has_any(draft, ["hot", "heat wave", "scorching"]):
        issues.append(f"Temp={t}°C but mentions hot")
    if pr < 1 and _has_any(draft, ["heavy rain", "flooding", "downpour", "torrential"]):
        issues.append(f"Precip={pr}mm but mentions heavy rain")
    if pr > 30 and _has_any(draft, ["no rain", "dry conditions", "clear and sunny"]):
        issues.append(f"Precip={pr}mm but says dry")
    if ws < 5 and _has_any(draft, ["storm-force", "gale", "destructive"]):
        issues.append(f"Wind={ws}m/s but mentions storm")
    if p > 1015 and _has_any(draft, ["cyclone", "cyclonic", "deep depression"]):
        issues.append(f"Pressure={p}hPa but mentions cyclone")
    if "snow" in draft.lower() and t > 5:
        issues.append(f"Snow mentioned but temp={t}°C")

    for kw in HALLUCINATION_KEYWORDS:
        if kw in draft.lower():
            issues.append(f"Hallucination: {kw}")
    for marker in SPECULATION_MARKERS:
        if marker in draft.lower():
            issues.append(f"Speculation: '{marker}'")

    return len(issues) == 0, issues


def run_multi_agent(cases_df, model=None, max_retries=3):
    m = model or OLLAMA_MODEL_PRIMARY
    results = []
    for _, row in cases_df.iterrows():
        interp = interpret_case(row)
        log.info(f"  Multi-Agent ({m}): case {row['case_id']} — {row['event_name']}")

        retry_issues = None
        explanation = ""
        attempts = 0
        fallback = False

        for attempt in range(1, max_retries + 1):
            attempts = attempt
            if retry_issues:
                prompt = AGENT2_RETRY_PROMPT.format(synoptic=interp["synoptic"], issues="\n".join(retry_issues))
            else:
                prompt = AGENT2_PROMPT.format(synoptic=interp["synoptic"])

            draft = call_ollama(prompt, model=m)
            if not draft:
                continue

            valid, issues = validate_explanation(draft, interp)
            if valid:
                explanation = draft
                break
            log.warning(f"    Validation failed (attempt {attempt}): {issues}")
            retry_issues = issues

        if not explanation:
            parts = [f"Weather report for {interp['location']} on {interp['date']}:"]
            parts.append(f"Temperature is {interp['temp_c']}°C ({interp['temp_class']}).")
            if interp["precip_mm"] >= 0.1:
                parts.append(f"Rainfall of {interp['precip_mm']} mm ({interp['precip_class']}) recorded.")
            else:
                parts.append("No significant rainfall.")
            parts.append(f"Winds {interp['wind_class']} at {interp['wind_ms']} m/s from {interp['wind_dir']}.")
            parts.append(f"Pressure {interp['pressure_hpa']} hPa ({interp['pressure_class']}).")
            if interp["risk_flags"]:
                parts.append(f"Advisory: {', '.join(f.replace('_',' ').lower() for f in interp['risk_flags'])}.")
            explanation = " ".join(parts)
            fallback = True

        results.append({
            "case_id": row["case_id"], "event_name": row["event_name"],
            "location": row["location"], "date": row["date"],
            "synoptic": interp["synoptic"],
            "generated_explanation": explanation,
            "reference_explanation": row.get("reference_explanation", ""),
            "system": f"Multi-Agent ({m})",
            "model": m, "attempts": attempts, "fallback": fallback,
        })
    return pd.DataFrame(results)


# ═══════════════════════════════════════════════════════════════
# EVALUATION
# ═══════════════════════════════════════════════════════════════
def compute_metrics(all_systems):
    from rouge_score import rouge_scorer
    import nltk
    try: nltk.data.find("tokenizers/punkt_tab")
    except LookupError: nltk.download("punkt_tab", quiet=True)
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction

    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    smooth = SmoothingFunction().method1
    stop_words = {"the","a","an","is","are","was","were","be","been","being","have","has",
                  "had","do","does","did","will","would","could","should","may","might",
                  "shall","can","to","of","in","for","on","with","at","by","from","as",
                  "into","through","during","before","after","that","this","these","those",
                  "it","its","and","or","but","not","no","nor","so","if","than","too",
                  "very","just","about","above","also","because","such","which","who",
                  "whom","what","when","where","how","all","each","both","more","most",
                  "other","some","any","only","own","same"}

    comparison = {}
    for name, df in all_systems.items():
        ev = df[df["reference_explanation"].str.len() > 10].copy()
        if len(ev) == 0: continue

        r1, r2, rL, bl = [], [], [], []
        hall_ct = 0

        for _, row in ev.iterrows():
            ref = str(row["reference_explanation"])
            hyp = str(row["generated_explanation"])
            syn = str(row["synoptic"])

            s = scorer.score(ref, hyp)
            r1.append(s["rouge1"].fmeasure); r2.append(s["rouge2"].fmeasure); rL.append(s["rougeL"].fmeasure)
            bl.append(sentence_bleu([ref.lower().split()], hyp.lower().split(), smoothing_function=smooth))

            src = set(ref.lower().split()) | set(syn.lower().split())
            hw = set(hyp.lower().split())
            ch, cs = hw - stop_words, src - stop_words
            if len(ch) > 0 and len(ch - cs) / len(ch) > 0.55:
                hall_ct += 1

        fb_ct = ev["fallback"].sum() if "fallback" in ev.columns else 0
        comparison[name] = {
            "cases": len(ev),
            "rouge1": round(np.mean(r1), 4), "rouge2": round(np.mean(r2), 4), "rougeL": round(np.mean(rL), 4),
            "avg_bleu": round(np.mean(bl), 4),
            "hallucination_rate": round(hall_ct / max(len(ev), 1), 4),
            "avg_attempts": round(ev["attempts"].mean(), 2) if "attempts" in ev.columns else 1,
            "fallback_count": int(fb_ct),
        }
    return comparison


# ═══════════════════════════════════════════════════════════════
# MAIN
# ═══════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-alt", action="store_true", help="Skip alternative LLM test")
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("Weather XAI — Baselines & Comparison Framework")
    log.info("=" * 60)

    df = pd.read_csv(CASES_CSV)
    log.info(f"Loaded {len(df)} historical case studies")

    all_systems = {}

    log.info("\n--- System 1: Rule-Based Template ---")
    t0 = time.time()
    all_systems["Rule-Based"] = run_rule_based(df)
    log.info(f"  Done in {time.time()-t0:.1f}s")

    log.info(f"\n--- System 2: Single-LLM ({OLLAMA_MODEL_PRIMARY}) ---")
    t0 = time.time()
    all_systems[f"Single-LLM ({OLLAMA_MODEL_PRIMARY})"] = run_single_llm(df, OLLAMA_MODEL_PRIMARY)
    log.info(f"  Done in {time.time()-t0:.1f}s")

    log.info(f"\n--- System 3: Multi-Agent ({OLLAMA_MODEL_PRIMARY}) ---")
    t0 = time.time()
    all_systems[f"Multi-Agent ({OLLAMA_MODEL_PRIMARY})"] = run_multi_agent(df, OLLAMA_MODEL_PRIMARY)
    log.info(f"  Done in {time.time()-t0:.1f}s")

    if not args.skip_alt:
        log.info(f"\n--- System 4: Single-LLM ALT ({OLLAMA_MODEL_ALT}) ---")
        t0 = time.time()
        all_systems[f"Single-LLM ({OLLAMA_MODEL_ALT})"] = run_single_llm(df, OLLAMA_MODEL_ALT)
        log.info(f"  Done in {time.time()-t0:.1f}s")

        log.info(f"\n--- System 5: Multi-Agent ALT ({OLLAMA_MODEL_ALT}) ---")
        t0 = time.time()
        all_systems[f"Multi-Agent ({OLLAMA_MODEL_ALT})"] = run_multi_agent(df, OLLAMA_MODEL_ALT)
        log.info(f"  Done in {time.time()-t0:.1f}s")

    for name, res_df in all_systems.items():
        fname = OUTPUT_DIR / f"{name.lower().replace(' ','_').replace('(','').replace(')','').replace(':','')}_results.csv"
        res_df.to_csv(fname, index=False)

    log.info("\n--- Computing Metrics ---")
    comparison = compute_metrics(all_systems)

    with open(OUTPUT_DIR / "weather_comparison_metrics.json", "w") as f:
        json.dump(comparison, f, indent=2)

    log.info("\n" + "=" * 80)
    log.info("COMPARISON RESULTS")
    log.info("=" * 80)
    hdr = f"{'System':<30} {'Cases':>5} {'R-1':>6} {'R-2':>6} {'R-L':>6} {'BLEU':>6} {'Hall%':>6} {'Att':>4}"
    log.info(hdr)
    log.info("-" * 80)
    for name, m in comparison.items():
        log.info(f"{name:<30} {m['cases']:>5} {m['rouge1']:>6.4f} {m['rouge2']:>6.4f} "
                 f"{m['rougeL']:>6.4f} {m['avg_bleu']:>6.4f} {m['hallucination_rate']:>6.4f} {m['avg_attempts']:>4.1f}")

    log.info(f"\nResults saved to {OUTPUT_DIR}/")
