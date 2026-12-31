"""Open every dashboard page and press its main button. No network or model download."""
import os

import pytest
from streamlit.testing.v1 import AppTest

import data_collector
import sentiment_analyzer

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


@pytest.fixture
def app(monkeypatch):
    def offline(*args, **kwargs):
        raise ConnectionError("offline test")

    monkeypatch.setattr(data_collector, "_retry", offline)
    monkeypatch.setattr(data_collector, "NEWS_API_KEY", "")
    monkeypatch.setattr(sentiment_analyzer.MarketSentimentAnalyzer, "_load_model", lambda self: None)
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.session_state["data"] = data_collector.DataCollector().load_sample_data()
    return at


@pytest.mark.parametrize("page, button", [
    ("Home", None),
    ("Market Forecast", "Run Forecast"),
    ("Stock Analysis", "Analyse"),
    ("Customer Segmentation", "Run Segmentation"),
    ("News Pulse", "Fetch"),
    ("Economy Dashboard", None),
    ("Settings", None),
])
def test_page_runs_without_errors(app, page, button):
    nav = app.sidebar.radio[0]
    nav.set_value(next(o for o in nav.options if page in o)).run()
    if page == "Market Forecast":
        next(s for s in app.selectbox if s.label == "Forecast model").set_value("Linear").run()
    if button:
        next(b for b in app.button if button in b.label).click().run()
    assert not app.exception
    assert not app.error
