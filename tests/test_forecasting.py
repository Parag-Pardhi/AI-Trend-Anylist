import numpy as np
import pandas as pd
import pytest

from forecasting_models import TimeSeriesForecaster


@pytest.fixture
def series():
    idx = pd.date_range("2024-01-01", periods=120, freq="D")
    rng = np.random.default_rng(0)
    return pd.Series(100 + np.arange(120) * 0.5 + rng.normal(0, 1, 120), index=idx)


def test_linear_forecast_length(series):
    out = TimeSeriesForecaster().linear_forecast(series, periods=10)
    assert len(out["forecast"]) == 10
    assert "metrics" in out


def test_random_forest_forecast_length(series):
    out = TimeSeriesForecaster().random_forest_forecast(series, periods=7, n_estimators=20)
    assert len(out["forecast"]) == 7


def test_metrics_perfect_prediction():
    f = TimeSeriesForecaster()
    m = f._metrics(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0, 3.0]))
    assert m["mae"] == 0 and m["rmse"] == 0
