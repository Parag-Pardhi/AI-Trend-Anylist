# 📊 AI Trend Analyst — v2.0

> **Advanced AI-powered market analysis platform** — Forecasting · Segmentation · Sentiment · Technical Analysis

Built by **Parag Pardhi** | AI/ML Engineer

![CI](https://github.com/Parag-Pardhi/AI-Trend-Anylist/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

---

## ✨ Features

| Module | Capabilities |
|--------|-------------|
| 📈 **Market Forecasting** | Prophet, ARIMA (auto-order), Random Forest, XGBoost, Linear baseline |
| 📊 **Stock Analysis** | Candlestick, RSI, MACD, Bollinger Bands, VCP pattern, trend signals |
| 👥 **Customer Segmentation** | RFM analysis, Behavioural K-Means, DBSCAN, Agglomerative |
| 💭 **Sentiment Analysis** | Transformer NLP (3-class), TextBlob fallback, batch mode |
| 📰 **News Pulse** | Live headlines with a NewsAPI key (sample headlines without one), bulk NLP sentiment scoring |
| 🌐 **Economy Dashboard** | Dashboard demo on **simulated** macro indicators, correlation heatmaps |

---

## 🚀 Quick Start

### 1. Clone & install

```bash
git clone https://github.com/Parag-Pardhi/AI-Trend-Anylist.git
cd AI-Trend-Anylist

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt

# Download NLTK data (one-time)
python -c "import nltk; nltk.download('vader_lexicon')"
```

### 2. Configure environment variables

```bash
cp .env.example .env
# Edit .env and add your API keys
```

### 3. Run

```bash
streamlit run app.py
```

Open http://localhost:8501 in your browser.

---

## 🧪 Tests

```bash
python scripts/make_sample_data.py
pip install pytest
pytest -q
```

CI runs the same suite on every push (see `.github/workflows/ci.yml`).

---

## 🔧 Configuration

All settings live in `config.py` and are overrideable via `.env`:

| Variable | Description | Default |
|----------|-------------|---------|
| `NEWS_API_KEY` | [newsapi.org](https://newsapi.org) key for live headlines | *(optional)* |
| `ALPHA_VANTAGE_API_KEY` | Alpha Vantage for extended financial data | *(optional)* |

---

## 🏗️ Project Structure

```
AI-Trend-Anylist/
├── app.py                    # Streamlit main application (v2.0)
├── config.py                 # Centralised settings & colour palette
├── data_collector.py         # Data ingestion (yfinance, NewsAPI, synthetic)
├── sentiment_analyzer.py     # NLP sentiment (Transformer → TextBlob fallback)
├── forecasting_models.py     # Prophet, ARIMA, RF, XGBoost, Linear
├── clustering_analysis.py    # RFM, K-Means, DBSCAN, Agglomerative
├── requirements.txt
├── .env.example
├── .gitignore
├── data/
│   └── sample_retail_data.csv
├── logs/                     # Auto-created; daily rotating log files
└── utils/
    ├── __init__.py
    ├── data_preprocessor.py
    ├── logger.py             # 🆕 Centralised logging
    └── visualization.py
```

---

## 📈 Model Reference

### Forecasting

| Model | Best For | Notes |
|-------|----------|-------|
| **Prophet** | Seasonal, trend-heavy series | Handles holidays; yields confidence bands |
| **ARIMA** | Stationary / weakly seasonal data | Auto order selection via AIC grid search |
| **Random Forest** | Non-linear patterns | 14-day lookback, iterative multi-step |
| **XGBoost** | Complex non-linear trends | Gradient-boosted; fastest on large datasets |
| **Linear** | Quick baseline | R² and slope reported |

### Sentiment Labels

| Label | Interpretation |
|-------|---------------|
| **POSITIVE / BULLISH** | > 50% of texts positive |
| **NEGATIVE / BEARISH** | > 50% of texts negative |
| **NEUTRAL / MIXED** | Neither threshold met |

---

## 🧩 Key Improvements (v2.0 vs v1.0)

| Area | v1.0 | v2.0 |
|------|------|------|
| Config | `os.getenv` scattered | Centralised `config.py` |
| Logging | `print()` statements | Structured `utils/logger.py` |
| Retry logic | None | Exponential backoff on API calls |
| Caching | `@st.cache_resource` only | TTL in-memory cache in DataCollector |
| Stock data | VCP bug (Returns used before computed) | Fixed dependency ordering |
| Forecasting | No XGBoost; no ARIMA CI | XGBoost added; ARIMA confidence intervals |
| Sentiment | textblob not in requirements | Added; fallback chain documented |
| News | Placeholder only | NewsAPI + curated fallback |
| UI | Basic CSS | Dark professional theme, 8 pages |
| Export | None | CSV download on every page |

---

## ⚠️ Scope

- The Economy Dashboard uses randomly generated figures, not real statistics.
- If Yahoo Finance is unreachable, stock pages show generated prices with a warning.
- Forecast error metrics are measured on the training data, not on held-out data.

An analytics and learning project, not financial advice or a trading system. Forecasts and sentiment signals are not guaranteed predictions.

---

## 🛡️ License

MIT — free to use and modify.

---

## 👤 Author

**Parag Pardhi** — AI/ML Engineer, Nagpur, India  
[LinkedIn](https://www.linkedin.com/in/parag-pardhi) · [GitHub](https://github.com/Parag-Pardhi) · paragpardhi9@gmail.com
