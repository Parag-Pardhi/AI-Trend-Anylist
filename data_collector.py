"""
data_collector.py – Market data collection with retry logic, TTL caching,
news headlines, and support for both Indian and global equities.
"""

import os
import time
import random
import requests
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime, timedelta
from functools import lru_cache
from typing import Optional, Dict, List
import warnings

warnings.filterwarnings("ignore")

from config import (
    INDIAN_STOCKS, US_STOCKS,
    CACHE_TTL_SECONDS, MAX_RETRY_ATTEMPTS, RETRY_BACKOFF_SECONDS,
    NEWS_API_KEY, ALPHA_VANTAGE_API_KEY, SAMPLE_DATA_PATH,
)
from utils.logger import get_logger

logger = get_logger(__name__)


class _TTLCache:
    """Simple time-to-live in-memory cache."""

    def __init__(self, ttl: int = CACHE_TTL_SECONDS):
        self._store: Dict[str, tuple] = {}
        self.ttl = ttl

    def get(self, key: str):
        if key in self._store:
            value, expires_at = self._store[key]
            if time.time() < expires_at:
                return value
            del self._store[key]
        return None

    def set(self, key: str, value):
        self._store[key] = (value, time.time() + self.ttl)

    def clear(self):
        self._store.clear()


def _retry(fn, *args, retries: int = MAX_RETRY_ATTEMPTS, backoff: float = RETRY_BACKOFF_SECONDS, **kwargs):
    """Call *fn* with exponential-backoff retry."""
    for attempt in range(1, retries + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == retries:
                raise
            wait = backoff * (2 ** (attempt - 1)) + random.uniform(0, 0.5)
            logger.warning(f"Attempt {attempt}/{retries} failed ({exc}). Retrying in {wait:.1f}s …")
            time.sleep(wait)


class DataCollector:
    """
    Unified data collection layer.

    Provides:
    - Historical OHLCV data (yfinance) with VCP + trend signals
    - Economic indicator simulation
    - News headlines (NewsAPI) with graceful fallback
    - Sample / synthetic retail dataset
    - Data quality validation and basic preprocessing
    """

    def __init__(self):
        self._cache = _TTLCache()

    # ── Symbol Helpers ──────────────────────────────────────────────────────

    def resolve_symbol(self, symbol: str) -> str:
        """Return the Yahoo Finance ticker for *symbol*."""
        upper = symbol.upper().strip()
        if upper in INDIAN_STOCKS:
            return INDIAN_STOCKS[upper]
        if upper in US_STOCKS:
            return US_STOCKS[upper]
        # Already a fully-qualified Yahoo symbol
        if any(upper.endswith(sfx) for sfx in (".NS", ".BO", ".L", ".DE", ".T")):
            return upper
        return upper

    def search_stocks(self, query: str) -> List[Dict]:
        """Fuzzy search across Indian + US stock dictionaries."""
        q = query.upper().strip()
        results: List[Dict] = []
        for name, symbol in INDIAN_STOCKS.items():
            if q in name or q in symbol:
                results.append({"name": name, "symbol": symbol, "market": "NSE India"})
        for name, symbol in US_STOCKS.items():
            if q in name or q in symbol:
                results.append({"name": name, "symbol": symbol, "market": "US"})
        return results[:10]

    # ── Stock Data ──────────────────────────────────────────────────────────

    def get_stock_data(self, symbol: str, period: str = "1y") -> Optional[pd.DataFrame]:
        """
        Fetch OHLCV data from Yahoo Finance with TTL cache + retry.
        Adds RSI, moving averages, VCP and trend signals.
        """
        yahoo_symbol = self.resolve_symbol(symbol)
        cache_key = f"stock_{yahoo_symbol}_{period}"
        cached = self._cache.get(cache_key)
        if cached is not None:
            logger.info(f"Cache hit: {cache_key}")
            return cached

        try:
            raw = _retry(self._fetch_yf, yahoo_symbol, period)
        except Exception as exc:
            logger.error(f"All retries failed for {yahoo_symbol}: {exc}. Using synthetic data.")
            raw = self._generate_sample_stock_data(symbol)

        if raw is None or raw.empty:
            logger.warning(f"No data for {yahoo_symbol}, generating synthetic fallback.")
            raw = self._generate_sample_stock_data(symbol)

        enriched = self._enrich_stock_data(raw)
        self._cache.set(cache_key, enriched)
        logger.info(f"Fetched {len(enriched)} rows for {yahoo_symbol} ({period})")
        return enriched

    def _fetch_yf(self, yahoo_symbol: str, period: str) -> pd.DataFrame:
        ticker = yf.Ticker(yahoo_symbol)
        df = ticker.history(period=period)
        if df.empty and not any(yahoo_symbol.endswith(s) for s in (".NS", ".BO")):
            ticker = yf.Ticker(f"{yahoo_symbol}.NS")
            df = ticker.history(period=period)
        return df

    def _enrich_stock_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add technical indicators in the correct dependency order."""
        df = df.copy()

        # ── Returns (needed by VCP) ──────────────────────────────────────
        df["Returns"]    = df["Close"].pct_change()
        df["Volatility"] = df["Returns"].rolling(20).std()

        # ── Moving Averages ──────────────────────────────────────────────
        for w in (5, 10, 20, 50):
            df[f"MA_{w}"] = df["Close"].rolling(w).mean()

        # ── RSI ──────────────────────────────────────────────────────────
        delta    = df["Close"].diff()
        gain     = delta.clip(lower=0)
        loss     = -delta.clip(upper=0)
        avg_gain = gain.rolling(14).mean()
        avg_loss = loss.rolling(14).mean()
        rs       = avg_gain / avg_loss.replace(0, np.nan)
        df["RSI"] = 100 - (100 / (1 + rs))

        # ── MACD ─────────────────────────────────────────────────────────
        ema12        = df["Close"].ewm(span=12).mean()
        ema26        = df["Close"].ewm(span=26).mean()
        df["MACD"]        = ema12 - ema26
        df["MACD_Signal"] = df["MACD"].ewm(span=9).mean()
        df["MACD_Hist"]   = df["MACD"] - df["MACD_Signal"]

        # ── Bollinger Bands ──────────────────────────────────────────────
        df["BB_Mid"]   = df["Close"].rolling(20).mean()
        bb_std         = df["Close"].rolling(20).std()
        df["BB_Upper"] = df["BB_Mid"] + 2 * bb_std
        df["BB_Lower"] = df["BB_Mid"] - 2 * bb_std

        # ── VCP Pattern ──────────────────────────────────────────────────
        df = self._calculate_vcp_pattern(df)

        # ── Trend Signals ────────────────────────────────────────────────
        df = self._detect_trend_signals(df)

        return df

    def _calculate_vcp_pattern(self, df: pd.DataFrame) -> pd.DataFrame:
        """Volatility Contraction Pattern indicators."""
        try:
            hl        = df["High"] - df["Low"]
            hc        = (df["High"] - df["Close"].shift()).abs()
            lc        = (df["Low"]  - df["Close"].shift()).abs()
            tr        = pd.concat([hl, hc, lc], axis=1).max(axis=1)
            df["ATR"] = tr.rolling(14).mean()

            df["Vol_20"]    = df["Returns"].rolling(20).std()
            df["Vol_10"]    = df["Returns"].rolling(10).std()
            df["VCP_Ratio"] = df["Vol_10"] / df["Vol_20"].replace(0, np.nan)
            df["VCP_Signal"]= df["VCP_Ratio"] < 0.8

            df["Price_Range_Pct"] = (
                df["High"].rolling(20).max() - df["Low"].rolling(20).min()
            ) / df["Close"] * 100
            df["Tight_Consolidation"] = df["Price_Range_Pct"] < 15
        except Exception as exc:
            logger.warning(f"VCP calculation skipped: {exc}")
        return df

    def _detect_trend_signals(self, df: pd.DataFrame) -> pd.DataFrame:
        """MA-crossover and price-vs-MA trend classification."""
        try:
            above_20  = df["Close"] > df["MA_20"]
            above_50  = df["Close"] > df["MA_50"]

            df["Golden_Cross"] = (
                (df["MA_20"] > df["MA_50"]) &
                (df["MA_20"].shift() <= df["MA_50"].shift())
            )
            df["Death_Cross"]  = (
                (df["MA_20"] < df["MA_50"]) &
                (df["MA_20"].shift() >= df["MA_50"].shift())
            )
            df["Volume_Surge"] = df["Volume"] > df["Volume"].rolling(20).mean() * 1.5

            conditions = [
                (above_20 & above_50),
                (~above_20 & ~above_50),
            ]
            choices = ["Bullish", "Bearish"]
            df["Trend"] = np.select(conditions, choices, default="Neutral")
        except Exception as exc:
            logger.warning(f"Trend detection skipped: {exc}")
            df["Trend"] = "Neutral"
        return df

    def _generate_sample_stock_data(self, symbol: str) -> pd.DataFrame:
        """Synthetic stock data with a slight upward drift."""
        dates  = pd.date_range(end=datetime.now(), periods=365, freq="D")
        prices = [100.0]
        for _ in range(len(dates) - 1):
            chg = np.random.normal(0.001, 0.02)
            prices.append(max(prices[-1] * (1 + chg), 1.0))

        close  = np.array(prices)
        high   = close * (1 + np.random.uniform(0, 0.03, len(close)))
        low    = close * (1 - np.random.uniform(0, 0.03, len(close)))
        open_  = np.roll(close, 1); open_[0] = close[0]
        volume = np.random.lognormal(15, 0.5, len(dates)).astype(int)

        df = pd.DataFrame(
            {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
            index=dates,
        )
        df.attrs["synthetic"] = True
        return df

    # ── Sample / Retail Dataset ─────────────────────────────────────────────

    def load_sample_data(self) -> pd.DataFrame:
        """Return sample retail dataset (file or generated)."""
        if os.path.exists(SAMPLE_DATA_PATH):
            try:
                return pd.read_csv(SAMPLE_DATA_PATH, parse_dates=["date"])
            except Exception as exc:
                logger.warning(f"Could not read {SAMPLE_DATA_PATH}: {exc}. Generating …")
        return self._generate_sample_data()

    def _generate_sample_data(self) -> pd.DataFrame:
        """Generate two years of realistic synthetic retail data."""
        dates    = pd.date_range("2022-01-01", "2024-01-01", freq="D")
        n        = len(dates)
        trend    = np.linspace(1000, 1500, n)
        seasonal = np.sin(2 * np.pi * np.arange(n) / 365.25) * 200 + 100
        weekly   = np.sin(2 * np.pi * np.arange(n) / 7) * 50
        noise    = np.random.normal(0, 50, n)
        sales    = np.maximum(trend + seasonal + weekly + noise, 0)

        customers = np.random.poisson(sales / 10)
        aov       = np.where(customers > 0, sales / customers, 0)

        cats = ["Electronics", "Clothing", "Home_Garden", "Sports", "Books"]
        cat_w = np.random.dirichlet([1]*5, n)
        age_w = np.random.dirichlet([0.2, 0.3, 0.25, 0.15, 0.1], n)

        df = pd.DataFrame(
            {
                "Date": dates,
                "Sales": sales.round(2),
                "Customers": customers,
                "Average_Order_Value": aov.round(2),
                **{f"{c}_Sales": (sales * cat_w[:, i]).round(2) for i, c in enumerate(cats)},
                "Return_Rate":           np.random.uniform(0.05, 0.15, n).round(3),
                "Customer_Satisfaction": np.random.uniform(3.5, 5.0, n).round(2),
                "Marketing_Spend":       (sales * np.random.uniform(0.05, 0.12, n)).round(2),
                "NPS_Score":             np.random.randint(20, 80, n),
                "Repeat_Purchase_Rate":  np.random.uniform(0.2, 0.6, n).round(3),
            }
        )
        df.set_index("Date", inplace=True)
        return df

    # ── News Headlines ──────────────────────────────────────────────────────

    def get_news_headlines(self, query: str, limit: int = 10) -> List[Dict]:
        """
        Fetch headlines via NewsAPI (requires NEWS_API_KEY env var).
        Falls back to curated sample headlines if key not set or call fails.
        """
        if NEWS_API_KEY:
            try:
                resp = _retry(
                    requests.get,
                    "https://newsapi.org/v2/everything",
                    params={
                        "q": query,
                        "sortBy": "publishedAt",
                        "pageSize": limit,
                        "language": "en",
                        "apiKey": NEWS_API_KEY,
                    },
                    timeout=10,
                )
                resp.raise_for_status()
                articles = resp.json().get("articles", [])
                return [
                    {
                        "title": a.get("title", ""),
                        "description": a.get("description", ""),
                        "url": a.get("url", "#"),
                        "published_at": a.get("publishedAt", ""),
                        "source": a.get("source", {}).get("name", ""),
                    }
                    for a in articles
                ]
            except Exception as exc:
                logger.warning(f"NewsAPI request failed: {exc}. Using sample headlines.")

        # ── Sample headlines (no API key required) ───────────────────────
        return self._sample_headlines(query, limit)

    def _sample_headlines(self, query: str, limit: int) -> List[Dict]:
        templates = [
            f"{query} shares rally on strong quarterly earnings",
            f"Analysts upgrade {query} citing robust demand outlook",
            f"{query} faces headwinds amid global supply-chain disruptions",
            f"Institutional investors increase stake in {query}",
            f"{query} announces new product line, market reacts positively",
            f"Regulatory concerns weigh on {query} stock",
            f"{query} beats revenue estimates for the third consecutive quarter",
            f"Short sellers increase bets against {query}",
            f"{query} management signals optimism about H2 growth",
            f"Dividend hike from {query} boosts investor confidence",
        ]
        return [
            {"title": t, "description": "", "url": "#", "published_at": "", "source": "Sample"}
            for t in random.sample(templates, min(limit, len(templates)))
        ]

    # ── Economic Indicators ─────────────────────────────────────────────────

    def get_economic_indicators(self, country: str = "India") -> pd.DataFrame:
        """Return simulated 5-year monthly economic indicators for *country*."""
        dates = pd.date_range(end=datetime.now(), periods=60, freq="ME")
        params = {
            "India":   dict(GDP=6.5, Inflation=5.8, Unemployment=7.2, Policy_Rate=6.5,  Industrial_Production=4.2),
            "US":      dict(GDP=2.5, Inflation=3.0, Unemployment=4.0, Policy_Rate=5.25, Consumer_Confidence=100),
            "UK":      dict(GDP=1.8, Inflation=2.1, Unemployment=3.8, Policy_Rate=5.25),
            "Germany": dict(GDP=1.2, Inflation=2.4, Unemployment=5.5, Policy_Rate=4.5),
            "Japan":   dict(GDP=1.0, Inflation=2.8, Unemployment=2.6, Policy_Rate=0.1),
        }.get(country, dict(GDP=2.5, Inflation=3.0, Unemployment=4.0, Policy_Rate=5.0))

        rows = {}
        for indicator, mean_val in params.items():
            rows[indicator] = np.random.normal(mean_val, mean_val * 0.1, len(dates)).round(2)

        return pd.DataFrame(rows, index=dates)

    # ── Data Quality ────────────────────────────────────────────────────────

    def validate_data_quality(self, df: pd.DataFrame) -> Dict:
        """Return a summary of data quality metrics."""
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outlier_counts: Dict[str, int] = {}

        for col in numeric_cols:
            q1, q3 = df[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            outlier_counts[col] = int(
                ((df[col] < q1 - 1.5 * iqr) | (df[col] > q3 + 1.5 * iqr)).sum()
            )

        return {
            "total_rows":          len(df),
            "total_columns":       len(df.columns),
            "missing_values":      int(df.isnull().sum().sum()),
            "missing_percentage":  round(df.isnull().sum().sum() / df.size * 100, 2),
            "duplicate_rows":      int(df.duplicated().sum()),
            "numeric_columns":     len(numeric_cols),
            "categorical_columns": len(df.select_dtypes(include=["object"]).columns),
            "outliers_by_column":  outlier_counts,
            "total_outliers":      sum(outlier_counts.values()),
        }

    def preprocess_raw_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Clean and cap outliers in a DataFrame."""
        processed = df.copy()
        num_cols = processed.select_dtypes(include=[np.number]).columns
        cat_cols = processed.select_dtypes(include=["object"]).columns

        processed[num_cols] = processed[num_cols].fillna(processed[num_cols].median())
        for col in cat_cols:
            mode = processed[col].mode()
            processed[col] = processed[col].fillna(mode.iloc[0] if not mode.empty else "Unknown")

        processed.drop_duplicates(inplace=True)

        for col in num_cols:
            q1, q3 = processed[col].quantile([0.25, 0.75])
            iqr = q3 - q1
            processed[col] = processed[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)

        return processed
