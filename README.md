# AI Market Trend Analysis

A modular Streamlit analytics application for exploring market time series, forecasting, segmentation, and text sentiment in one workflow.

## What it does
- **Market data:** loads local datasets and can collect market data through the existing data-collector module.
- **Forecasting:** exposes reusable time-series forecasting components and model comparison workflows.
- **Segmentation:** performs K-means-style clustering over prepared numeric features.
- **Sentiment:** provides transformer/NLP-based sentiment analysis workflows.
- **Dashboard:** interactive Plotly visualizations through Streamlit.

## Architecture
```text
Data Sources
    ↓
Data Collector → Preprocessor
    ↓
┌──────────────┬──────────────┬──────────────┐
│ Forecasting  │ Clustering   │ Sentiment    │
└──────────────┴──────────────┴──────────────┘
    ↓
Streamlit + Plotly Dashboard
```

## Run locally
Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

The repository includes `data/sample_retail_data.csv` for local experimentation. Some live-market features may require internet access and the upstream data provider may impose its own availability/rate limits.

## Tests / validation
```bash
python -m py_compile app.py data_collector.py forecasting_models.py clustering_analysis.py sentiment_analyzer.py
```

A GitHub Actions workflow runs the same syntax smoke test on pushes and pull requests.

## Repository hygiene
Generated Replit state and Python bytecode are intentionally excluded from the source repository. Do not commit credentials or Streamlit secrets.

## Important scope note
This is an analytics/learning project, not financial advice or a trading system. Forecasts and sentiment signals should not be interpreted as guaranteed future returns.

## Technologies
Python · Pandas · NumPy · scikit-learn · Prophet · XGBoost · Transformers · Plotly · Streamlit · yfinance
