# AI Trend Analyst

![CI](https://github.com/Parag-Pardhi/AI-Trend-Anylist/actions/workflows/ci.yml/badge.svg) ![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![License](https://img.shields.io/badge/license-MIT-green)

A Streamlit dashboard for time-series forecasting, customer segmentation, stock indicators and news sentiment. Every forecast is tested on days the model has not seen and compared with a simple baseline.

![Sales forecast with error scores and a confidence band](docs/forecast.jpg)

## Why the unseen-days test matters

The dashboard first measured error on the same data the models were trained on. That made the more flexible models look far better than they are. These are the results on the included sample data (540 days of synthetic retail sales, 30-day forecast, lower is better):

| Model | Average error on training data | Average error on unseen days |
|---|---|---|
| XGBoost | 27.8 | 147.4 |
| Random Forest | 55.0 | 147.3 |
| Prophet | 139.4 | 177.9 |
| Linear trend | 145.2 | 146.5 |
| ARIMA | 146.5 | 149.7 |
| Baseline: repeat the last known week | | 215.7 |

XGBoost looked five times better than a straight line, but on unseen days it was no better. The sample data is mostly noise, so this is the expected result, and it is one 30-day window rather than a benchmark. The dashboard now shows the unseen-days error and says whether the model beats the baseline.

## Features

| Page | What it does |
|---|---|
| Market Forecast | Prophet, ARIMA (order chosen by AIC), Random Forest, XGBoost and linear trend |
| Stock Analysis | Candlesticks, RSI, MACD, Bollinger Bands, ATR and trend signals from Yahoo Finance |
| Customer Segmentation | RFM analysis and behavioural clustering, with silhouette, Calinski-Harabasz and Davies-Bouldin scores |
| Sentiment Analysis | RoBERTa model with three classes, for one text or many |
| News Pulse | Headlines scored for sentiment (live with a NewsAPI key, sample headlines without) |
| Economy Dashboard | Layout demo on simulated figures |

![Customer segments from RFM analysis](docs/segmentation.jpg)

## Quick start

```bash
git clone https://github.com/Parag-Pardhi/AI-Trend-Anylist.git
cd AI-Trend-Anylist
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Open http://localhost:8501. The sentiment model is downloaded from Hugging Face on the first run.

No API key is needed. For live headlines, copy `.env.example` to `.env` and add a [NewsAPI](https://newsapi.org) key.

## Testing

```bash
pip install pytest
pytest -q
```

The tests cover forecasting, clustering, the unseen-days check and the labels on simulated data. They also open every main page and press its button, without network access or a model download. CI runs them on every push.

## Project layout

```text
app.py                    Streamlit pages
forecasting_models.py     Forecast models and the unseen-days check
clustering_analysis.py    RFM and behavioural clustering
sentiment_analyzer.py     RoBERTa sentiment, with fallbacks
data_collector.py         Yahoo Finance, NewsAPI and sample data
utils/                    Charts, preprocessing and logging
tests/                    Test suite
```

## Limitations

- The unseen-days check uses one window. Testing over several windows would be more reliable.
- The sample dataset is synthetic, and the Economy Dashboard uses random figures.
- If Yahoo Finance cannot be reached, stock pages show generated prices with a warning.
- This is a learning project, not financial advice or a trading system.

## License

MIT
