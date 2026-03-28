================================================================================
  FROM NUMBERS TO NARRATIVES:
  A MULTI-AGENT XAI SYSTEM FOR WEATHER FORECAST INTERPRETATION
  Code Submission
  Ganesh Krishnan | MS Data Science | LJMU | March 2026
================================================================================


PROJECT OVERVIEW
----------------
This project implements a multi-agent pipeline that converts raw meteorological
data into validated plain-English weather explanations. Three specialised agents
work in sequence, plus a conversational chatbot for interactive use.

  Agent 1 (Data Interpretation): Classifies weather parameters using India
           Meteorological Department thresholds. Pure Python, no LLM needed.
  Agent 2 (Reasoning Agent):     Generates 3-4 sentence narrative using
           Llama 3.2 (3B parameters) via Ollama.
  Agent 3 (Validation Agent):    Checks for contradictions, hallucinations,
           and speculation. Retries up to 3 times or falls back to a safe
           rule-based template.
  Chatbot: Gradio-based conversational interface wrapping the full pipeline.


FILES IN THIS SUBMISSION
------------------------

Core Pipeline:
  multi_agent_weather_xai.py           Main multi-agent pipeline (all 3 agents)
  multi_agent_weather_xai.ipynb        Jupyter Notebook version of the pipeline

Baseline Comparison:
  weather_baselines_comparison.py      Comparison framework: Rule-based template,
                                       Single LLM, and Multi-Agent pipeline
  weather_baselines_comparison.ipynb   Jupyter Notebook version of comparison

Consolidated Notebook:
  Weather_XAI_Complete_Pipeline.ipynb  Complete end-to-end notebook combining
                                       pipeline, baselines, chatbot, and ERA5
                                       download in a single interactive file

Conversational Bot:
  weather_chatbot.py                   Gradio-based conversational weather bot
                                       supporting location queries, event queries,
                                       custom data entry, and follow-up questions

Data Acquisition:
  download_era5_data.py                Helper script for downloading ERA5
                                       reanalysis data from Copernicus CDS
  download_gfs_data.py                 Helper script for downloading NOAA GFS
                                       forecast data from AWS S3

Data:
  weather_historical_cases.csv         200 historical Indian weather case studies
                                       with meteorological data; 50 include
                                       expert-written reference explanations
                                       for ROUGE and BLEU evaluation
  weather_sample_data.csv              30 sample weather records used during
                                       development and quick testing


PREREQUISITES
-------------
1. Python 3.10 or later
2. Ollama installed and running (https://ollama.ai)
3. Llama 3.2 model pulled:  ollama pull llama3.2:3b

Install Python dependencies:
  pip install -r requirements.txt

For the chatbot (optional):
  pip install gradio

For ERA5 data download (optional):
  pip install cdsapi


HOW TO RUN
----------

Step 1: Start Ollama
  Open a terminal and run:
    ollama serve

Step 2: Run the main pipeline
  Option A (Python script):
    python multi_agent_weather_xai.py

  Option B (Jupyter Notebook):
    jupyter notebook multi_agent_weather_xai.ipynb

  Option C (Consolidated Notebook — recommended):
    jupyter notebook Weather_XAI_Complete_Pipeline.ipynb

  The pipeline will:
    - Load weather_historical_cases.csv (200 case studies)
    - Process each case through Agent 1, Agent 2, Agent 3
    - Apply validation checks and retries (max 3 attempts)
    - Use fallback template if validation fails after 3 attempts
    - Save results to weather_xai_output.csv
    - Save metrics to weather_evaluation_metrics.json

Step 3: Run baseline comparison
    python weather_baselines_comparison.py

  This runs all five system configurations on the same 200 case studies:
    System 1: Rule-based template
    System 2: Single LLM (Llama 3.2 3B)
    System 3: Multi-Agent pipeline (Llama 3.2 3B)
    System 4: Single LLM (Llama 3.2 1B)
    System 5: Multi-Agent pipeline (Llama 3.2 1B)
  Produces comparative ROUGE scores, hallucination rates, data fidelity
  rates, and processing times.

Step 4: Run the conversational chatbot
    python weather_chatbot.py

  This launches a Gradio web interface at http://127.0.0.1:7860
  Open this URL in your browser to interact with the bot.

  You can:
    - Ask about locations: "What is the weather in Chennai?"
    - Ask about events: "Tell me about the Kerala floods"
    - Enter custom data: "temp:45, rain:0, wind:12, humidity:15,
                          pressure:1008, cloud:0.1"
    - Ask follow-ups: "Is it safe to travel?"

  If Gradio is not installed, the chatbot runs in terminal mode.

Step 5 (Optional): Download ERA5 data
    python download_era5_data.py

  Downloads real ERA5 reanalysis data from Copernicus Climate Data Store.
  Requires a CDS API key (free registration at
  https://cds.climate.copernicus.eu).


CONFIGURATION
-------------
Key settings in multi_agent_weather_xai.py:

  OLLAMA_MODEL = "llama3.2:3b"       Primary model (3B parameters)
  CONFIDENCE_THRESHOLD = 0.70        Threshold for validation confidence
  MAX_VALIDATION_RETRIES = 3         Number of retry attempts before fallback

Key settings in weather_chatbot.py:

  OLLAMA_MODEL = "llama3.2:3b"       Same as main pipeline
  Gradio launches on port 7860 by default


DATASET DETAILS
---------------
The 200 historical case studies in weather_historical_cases.csv span:
  - 10 event types: cyclones, extreme rainfall, heat waves, cold waves,
    dense fog, dust storms, thunderstorms, monsoon events, western
    disturbances, and fair weather controls
  - 47 distinct Indian cities and locations
  - 6-year period: February 2018 to May 2024
  - All four seasons and five geographic regions

50 of the 200 cases include expert-written reference explanations used
for ROUGE-1, ROUGE-2, ROUGE-L, and BLEU scoring. All 200 cases are
evaluated using data fidelity rate and hallucination rate.

Data sources:
  - ERA5 reanalysis (ECMWF) — primary meteorological variables
  - IMD gridded products — cross-verification of rainfall and temperature
  - NOAA GFS forecasts — supplementary comparison and temporal alignment

9 meteorological variables per case:
  temperature_2m, dewpoint_2m, humidity, precip_mm, wind_speed_ms,
  wind_direction, pressure_hpa, cloud_cover, solar_radiation_wm2


EXPECTED RESULTS (200-case corpus)
-----------------------------------
  Multi-Agent (3B) ROUGE-1:   0.38
  Multi-Agent (3B) ROUGE-2:   0.14
  Multi-Agent (3B) ROUGE-L:   0.23
  Data fidelity rate:         97%  (194/200 cases validated)
  Hallucination rate:          5%  (multi-agent 3B)
  Fallback cases:              6   (out of 200)
  Avg processing time:        5-15 seconds per case (CPU)

Note: Exact numbers may vary slightly depending on the Ollama model
version and system performance. LLM output is not fully deterministic.


SYSTEM REQUIREMENTS
-------------------
  OS:      Windows 10/11, macOS, or Linux
  RAM:     8 GB minimum (16 GB recommended for Llama 3.2 3B)
  Storage: ~5 GB for Ollama + model weights
  GPU:     Optional (CPU inference works, just slower)
  Browser: Any modern browser for the Gradio chatbot


CONTACT
-------
  Ganesh Krishnan
  MS Data Science
  Liverpool John Moores University
================================================================================
