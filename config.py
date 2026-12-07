"""
config.py – Centralised settings for AI Trend Analyst.
All environment variables are loaded here; every other module imports
from this file rather than calling os.getenv directly.
"""

import os
from dotenv import load_dotenv

load_dotenv()

# ── App Identity ────────────────────────────────────────────────────────────
APP_TITLE   = "AI Trend Analyst"
APP_VERSION = "2.0.0"
APP_ICON    = "📊"
APP_AUTHOR  = "Parag Pardhi"

# ── API Keys ────────────────────────────────────────────────────────────────
ALPHA_VANTAGE_API_KEY = os.getenv("ALPHA_VANTAGE_API_KEY", "")
NEWS_API_KEY          = os.getenv("NEWS_API_KEY", "")

# ── Sentiment Model ──────────────────────────────────────────────────────────
# Primary HuggingFace model; fallback to DistilBERT if load fails.
SENTIMENT_MODEL_PRIMARY  = "cardiffnlp/twitter-roberta-base-sentiment-latest"
SENTIMENT_MODEL_FALLBACK = "distilbert-base-uncased-finetuned-sst-2-english"

# ── Forecasting Defaults ────────────────────────────────────────────────────
DEFAULT_FORECAST_PERIODS   = 30   # days
DEFAULT_ARIMA_ORDER        = (2, 1, 2)
DEFAULT_ARIMA_SEASONAL     = (1, 1, 1, 12)

# ── Clustering Defaults ─────────────────────────────────────────────────────
DEFAULT_N_CLUSTERS         = 5
MAX_N_CLUSTERS             = 10
RANDOM_STATE               = 42

# ── Data Paths ──────────────────────────────────────────────────────────────
SAMPLE_DATA_PATH = os.path.join("data", "sample_retail_data.csv")

# ── Yahoo Finance / Data Collection ─────────────────────────────────────────
CACHE_TTL_SECONDS = 300   # 5 minutes
MAX_RETRY_ATTEMPTS = 3
RETRY_BACKOFF_SECONDS = 2

# ── Indian Stocks ────────────────────────────────────────────────────────────
INDIAN_STOCKS = {
    "RELIANCE": "RELIANCE.NS", "TCS": "TCS.NS", "INFY": "INFY.NS",
    "HDFCBANK": "HDFCBANK.NS", "ICICIBANK": "ICICIBANK.NS",
    "HINDUNILVR": "HINDUNILVR.NS", "BHARTIARTL": "BHARTIARTL.NS",
    "ITC": "ITC.NS", "KOTAKBANK": "KOTAKBANK.NS", "LT": "LT.NS",
    "SBIN": "SBIN.NS", "ASIANPAINT": "ASIANPAINT.NS",
    "MARUTI": "MARUTI.NS", "BAJFINANCE": "BAJFINANCE.NS",
    "HCLTECH": "HCLTECH.NS", "WIPRO": "WIPRO.NS",
    "ULTRACEMCO": "ULTRACEMCO.NS", "TITAN": "TITAN.NS",
    "NESTLEIND": "NESTLEIND.NS", "POWERGRID": "POWERGRID.NS",
    "ADANIPORTS": "ADANIPORTS.NS", "AXISBANK": "AXISBANK.NS",
    "TATAMOTORS": "TATAMOTORS.NS", "TATASTEEL": "TATASTEEL.NS",
    "SUNPHARMA": "SUNPHARMA.NS", "ONGC": "ONGC.NS",
    "NTPC": "NTPC.NS", "TECHM": "TECHM.NS",
}

# ── US Stocks Lookup ─────────────────────────────────────────────────────────
US_STOCKS = {
    "APPLE": "AAPL", "MICROSOFT": "MSFT", "GOOGLE": "GOOGL",
    "AMAZON": "AMZN", "TESLA": "TSLA", "META": "META",
    "NVIDIA": "NVDA", "NETFLIX": "NFLX", "ADOBE": "ADBE",
    "BERKSHIRE": "BRK-B", "JPMORGAN": "JPM", "VISA": "V",
}

# ── Colour Palette (used by visualisation layer) ────────────────────────────
COLORS = {
    "primary":    "#6C63FF",
    "secondary":  "#48CAE4",
    "positive":   "#2ECC71",
    "negative":   "#E74C3C",
    "neutral":    "#F39C12",
    "background": "#0F1117",
    "surface":    "#1A1D2E",
    "text":       "#E8E9F0",
    "muted":      "#8B8FA8",
    "gradient_start": "#6C63FF",
    "gradient_end":   "#48CAE4",
}
