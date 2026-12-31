import numpy as np
import pandas as pd

from forecasting_models import TimeSeriesForecaster
from utils.visualization import create_trend_chart


def _series(start, values):
    return pd.Series(values, index=pd.date_range(start, periods=len(values), freq="D"))


def test_trend_chart_draws_history_and_forecast():
    fig = create_trend_chart(_series("2024-01-01", np.arange(30.0)), _series("2024-01-31", np.arange(7.0)))
    assert [t.name for t in fig.data] == ["Historical Data", "Forecast"]
    assert not any("Error" in (a.text or "") for a in fig.layout.annotations)


def test_summary_does_not_contradict_a_decline():
    # Below the historical average, but rising inside the forecast window.
    notes = " ".join(TimeSeriesForecaster().generate_insights(
        _series("2024-01-01", [100.0] * 60), _series("2024-03-01", np.linspace(50, 60, 30))))
    assert "Declining" in notes
    assert "Expand" not in notes
