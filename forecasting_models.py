"""
forecasting_models.py – Multi-algorithm time-series forecasting.

Supported models
────────────────
  • Prophet  – handles seasonality, holidays, confidence intervals
  • ARIMA    – auto-order selection via AIC grid search
  • Random Forest – lagged-feature, iterative multi-step forecast
  • XGBoost  – gradient-boosted lagged-feature forecast
  • Linear   – lightweight baseline / fallback
"""

from __future__ import annotations

import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import seasonal_decompose

warnings.filterwarnings("ignore")

from config import DEFAULT_ARIMA_ORDER, DEFAULT_FORECAST_PERIODS, RANDOM_STATE
from utils.logger import get_logger

logger = get_logger(__name__)

_MONTH_NAMES = {
    1:"January", 2:"February", 3:"March", 4:"April", 5:"May", 6:"June",
    7:"July", 8:"August", 9:"September", 10:"October", 11:"November", 12:"December",
}


class TimeSeriesForecaster:
    """
    Unified forecasting interface.

    All forecast methods return a standardised dict with at minimum:
        forecast   – pd.Series (future dates → values)
        metrics    – dict  (MAE, RMSE, MAPE, …)
        model      – fitted model object (or string label for fallbacks)
    """

    def __init__(self):
        self.models:  Dict = {}
        self.scalers: Dict = {}

    # ── Prophet ─────────────────────────────────────────────────────────────

    def prophet_forecast(
        self,
        y: pd.Series,
        periods: int = DEFAULT_FORECAST_PERIODS,
        include_seasonality: bool = True,
    ) -> Dict:
        try:
            from prophet import Prophet  # lazy import – large dependency

            df_p = pd.DataFrame({"ds": y.index, "y": y.values})
            model = Prophet(
                yearly_seasonality  = include_seasonality,
                weekly_seasonality  = include_seasonality,
                daily_seasonality   = False,
                seasonality_mode    = "multiplicative" if include_seasonality else "additive",
            )
            if include_seasonality:
                model.add_seasonality("monthly",   period=30.5,  fourier_order=5)
                model.add_seasonality("quarterly", period=91.25, fourier_order=8)

            model.fit(df_p)
            future   = model.make_future_dataframe(periods=periods)
            forecast = model.predict(future)

            future_idx   = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=periods, freq="D")
            fcst_vals    = forecast["yhat"].iloc[-periods:].values
            hist_fcst    = forecast["yhat"].iloc[:-periods].values

            result = {
                "forecast": pd.Series(fcst_vals, index=future_idx),
                "model":    model,
                "metrics":  self._metrics(y.values, hist_fcst),
                "confidence_intervals": {
                    "lower": pd.Series(forecast["yhat_lower"].iloc[-periods:].values, index=future_idx),
                    "upper": pd.Series(forecast["yhat_upper"].iloc[-periods:].values, index=future_idx),
                },
                "components": {
                    "trend": pd.Series(forecast["trend"].iloc[-periods:].values, index=future_idx),
                },
            }
            self.models["prophet"] = model
            logger.info(f"Prophet: MAPE={result['metrics']['mape']:.2f}%")
            return result

        except Exception as exc:
            logger.error(f"Prophet failed: {exc}. Using linear fallback.")
            return self._fallback_forecast(y, periods)

    # ── ARIMA ────────────────────────────────────────────────────────────────

    def arima_forecast(
        self,
        y: pd.Series,
        periods: int = DEFAULT_FORECAST_PERIODS,
        order: Optional[Tuple] = None,
    ) -> Dict:
        try:
            if order is None:
                order = self._auto_arima_order(y)
                logger.info(f"Auto-selected ARIMA order: {order}")

            fitted = ARIMA(y, order=order).fit()
            fcst   = fitted.forecast(steps=periods)
            idx    = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=periods, freq="D")

            # Confidence interval (if available)
            try:
                summary_frame = fitted.get_forecast(steps=periods).summary_frame(alpha=0.05)
                ci_lower = pd.Series(summary_frame["mean_ci_lower"].values, index=idx)
                ci_upper = pd.Series(summary_frame["mean_ci_upper"].values, index=idx)
            except Exception:
                ci_lower = ci_upper = None

            result = {
                "forecast": pd.Series(fcst.values, index=idx),
                "model":    fitted,
                "metrics":  self._metrics(y.values[1:], fitted.fittedvalues.values),
                "order":    order,
                "aic":      fitted.aic,
                "bic":      fitted.bic,
            }
            if ci_lower is not None:
                result["confidence_intervals"] = {"lower": ci_lower, "upper": ci_upper}

            self.models["arima"] = fitted
            logger.info(f"ARIMA{order}: AIC={fitted.aic:.1f}  MAPE={result['metrics']['mape']:.2f}%")
            return result

        except Exception as exc:
            logger.error(f"ARIMA failed: {exc}. Using linear fallback.")
            return self._fallback_forecast(y, periods)

    # ── Random Forest ────────────────────────────────────────────────────────

    def random_forest_forecast(
        self,
        y: pd.Series,
        periods: int = DEFAULT_FORECAST_PERIODS,
        n_estimators: int = 200,
        lookback: int = 14,
    ) -> Dict:
        try:
            X, y_tr = self._lagged_features(y, lookback)
            scaler  = StandardScaler()
            Xs      = scaler.fit_transform(X)

            model   = RandomForestRegressor(
                n_estimators=n_estimators, random_state=RANDOM_STATE, n_jobs=-1
            )
            model.fit(Xs, y_tr)

            preds, last = [], y.values[-lookback:].tolist()
            for _ in range(periods):
                feat = scaler.transform(np.array(last[-lookback:]).reshape(1, -1))
                val  = float(model.predict(feat)[0])
                preds.append(val)
                last.append(val)

            idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=periods, freq="D")
            result = {
                "forecast":           pd.Series(preds, index=idx),
                "model":              model,
                "scaler":             scaler,
                "metrics":            self._metrics(y_tr, model.predict(Xs)),
                "feature_importance": dict(zip([f"lag_{i+1}" for i in range(lookback)], model.feature_importances_)),
                "lookback_period":    lookback,
            }
            self.models["random_forest"]  = model
            self.scalers["random_forest"] = scaler
            logger.info(f"RandomForest: MAPE={result['metrics']['mape']:.2f}%")
            return result

        except Exception as exc:
            logger.error(f"RandomForest failed: {exc}. Using linear fallback.")
            return self._fallback_forecast(y, periods)

    # ── XGBoost ──────────────────────────────────────────────────────────────

    def xgboost_forecast(
        self,
        y: pd.Series,
        periods: int = DEFAULT_FORECAST_PERIODS,
        lookback: int = 14,
        n_estimators: int = 300,
        learning_rate: float = 0.05,
    ) -> Dict:
        try:
            import xgboost as xgb  # lazy import

            X, y_tr = self._lagged_features(y, lookback)
            scaler  = StandardScaler()
            Xs      = scaler.fit_transform(X)

            model = xgb.XGBRegressor(
                n_estimators  = n_estimators,
                learning_rate = learning_rate,
                max_depth     = 5,
                random_state  = RANDOM_STATE,
                verbosity     = 0,
            )
            model.fit(Xs, y_tr)

            preds, last = [], y.values[-lookback:].tolist()
            for _ in range(periods):
                feat = scaler.transform(np.array(last[-lookback:]).reshape(1, -1))
                val  = float(model.predict(feat)[0])
                preds.append(val)
                last.append(val)

            idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=periods, freq="D")
            result = {
                "forecast": pd.Series(preds, index=idx),
                "model":    model,
                "scaler":   scaler,
                "metrics":  self._metrics(y_tr, model.predict(Xs)),
            }
            self.models["xgboost"]  = model
            self.scalers["xgboost"] = scaler
            logger.info(f"XGBoost: MAPE={result['metrics']['mape']:.2f}%")
            return result

        except Exception as exc:
            logger.error(f"XGBoost failed: {exc}. Using linear fallback.")
            return self._fallback_forecast(y, periods)

    # ── Linear (Baseline) ────────────────────────────────────────────────────

    def linear_forecast(
        self,
        y: pd.Series,
        periods: int = DEFAULT_FORECAST_PERIODS,
    ) -> Dict:
        try:
            X  = np.arange(len(y)).reshape(-1, 1)
            Xf = np.arange(len(y), len(y) + periods).reshape(-1, 1)
            model = LinearRegression().fit(X, y.values)
            idx   = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=periods, freq="D")

            result = {
                "forecast":   pd.Series(model.predict(Xf), index=idx),
                "model":      model,
                "metrics":    self._metrics(y.values, model.predict(X)),
                "slope":      float(model.coef_[0]),
                "intercept":  float(model.intercept_),
                "r_squared":  model.score(X, y.values),
            }
            self.models["linear"] = model
            logger.info(f"Linear: R²={result['r_squared']:.3f}  MAPE={result['metrics']['mape']:.2f}%")
            return result

        except Exception as exc:
            logger.error(f"Linear regression failed: {exc}.")
            return self._fallback_forecast(y, periods)

    # ── Holdout check ────────────────────────────────────────────────────────

    def holdout_metrics(self, forecast_fn, y: pd.Series, periods: int) -> Optional[Dict]:
        """
        Score a model on days it has not seen: hide the last days, forecast them,
        and compare with a baseline that repeats the last known week.

        Returns None if the series is too short or the model fell back.
        """
        days = min(periods, len(y) // 5)
        if days < 7:
            return None
        train, test = y.iloc[:-days], y.iloc[-days:].values
        result = forecast_fn(train, periods=days)
        if str(result["model"]).startswith("fallback"):
            return None
        return {
            "days":     days,
            "metrics":  self._metrics(test, result["forecast"].values),
            "baseline": self._metrics(test, np.resize(train.values[-7:], days)),
        }

    # ── Decomposition ────────────────────────────────────────────────────────

    def decompose_time_series(
        self,
        y: pd.Series,
        model: str = "additive",
        period: Optional[int] = None,
    ) -> Optional[Dict]:
        try:
            period = period or min(len(y) // 2, 365)
            result = seasonal_decompose(y, model=model, period=period)
            return {
                "trend":    result.trend,
                "seasonal": result.seasonal,
                "residual": result.resid,
                "observed": result.observed,
            }
        except Exception as exc:
            logger.error(f"Decomposition failed: {exc}")
            return None

    # ── Insights ─────────────────────────────────────────────────────────────

    def generate_insights(
        self, historical: pd.Series, forecast: pd.Series
    ) -> List[str]:
        insights: List[str] = []
        try:
            h_mean = historical.mean()
            f_mean = forecast.mean()
            pct    = (f_mean / h_mean - 1) * 100 if h_mean else 0

            if pct > 5:
                insights.append(f"📈 Growth trend forecast: +{pct:.1f}% vs historical average.")
            elif pct < -5:
                insights.append(f"📉 Declining trend forecast: {pct:.1f}% vs historical average.")
            else:
                insights.append("📊 Stable outlook – minimal change expected.")

            h_std, f_std = historical.std(), forecast.std()
            if f_std > h_std * 1.2:
                insights.append("⚠️ Forecast volatility is higher – consider risk buffers.")
            elif f_std < h_std * 0.8:
                insights.append("✅ Forecast is more stable than history.")

            if forecast.max() > historical.max():
                insights.append(
                    f"🎯 New projected peak: {forecast.max():.2f} "
                    f"(historical high: {historical.max():.2f})."
                )

            if len(forecast) >= 90:
                best  = forecast.groupby(forecast.index.month).mean().idxmax()
                worst = forecast.groupby(forecast.index.month).mean().idxmin()
                insights.append(
                    f"📅 Strongest month: {_MONTH_NAMES.get(best, best)} | "
                    f"Weakest: {_MONTH_NAMES.get(worst, worst)}."
                )

        except Exception as exc:
            insights.append(f"⚠️ Could not generate full insights: {exc}")

        return insights

    # ── Internal Helpers ─────────────────────────────────────────────────────

    def _lagged_features(
        self, y: pd.Series, lookback: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        X, targets = [], []
        vals = y.values
        for i in range(lookback, len(vals)):
            X.append(vals[i - lookback : i])
            targets.append(vals[i])
        return np.array(X), np.array(targets)

    def _auto_arima_order(
        self, y: pd.Series, max_p: int = 3, max_d: int = 2, max_q: int = 3
    ) -> Tuple[int, int, int]:
        best_aic, best_order = np.inf, DEFAULT_ARIMA_ORDER
        for p in range(max_p + 1):
            for d in range(max_d + 1):
                for q in range(max_q + 1):
                    try:
                        aic = ARIMA(y, order=(p, d, q)).fit().aic
                        if aic < best_aic:
                            best_aic, best_order = aic, (p, d, q)
                    except Exception:
                        continue
        return best_order

    def _metrics(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict:
        n = min(len(y_true), len(y_pred))
        yt, yp = y_true[-n:], y_pred[-n:]
        try:
            mae  = mean_absolute_error(yt, yp)
            rmse = np.sqrt(mean_squared_error(yt, yp))
            mape = mean_absolute_percentage_error(yt, yp) * 100
            bias = float(np.mean(yp) - np.mean(yt))
            return {
                "mae":           round(mae,  4),
                "rmse":          round(rmse, 4),
                "mape":          round(mape, 4),
                "bias":          round(bias, 4),
                "mean_actual":   round(float(np.mean(yt)), 4),
                "mean_forecast": round(float(np.mean(yp)), 4),
            }
        except Exception:
            return {"mae": 0, "rmse": 0, "mape": 0, "bias": 0,
                    "mean_actual": 0, "mean_forecast": 0}

    def _fallback_forecast(self, y: pd.Series, periods: int) -> Dict:
        """Guaranteed fallback – polynomial trend extrapolation."""
        try:
            x     = np.arange(len(y))
            poly  = np.polyfit(x, y.values, 1)
            fvals = np.polyval(poly, np.arange(len(y), len(y) + periods))
            idx   = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=periods, freq="D")
            return {
                "forecast": pd.Series(fvals, index=idx),
                "model":    "fallback_trend",
                "metrics":  self._metrics(y.values, np.polyval(poly, x)),
            }
        except Exception:
            mean_val = float(y.mean())
            idx = pd.date_range(y.index[-1] + pd.Timedelta(days=1), periods=periods, freq="D")
            return {
                "forecast": pd.Series([mean_val] * periods, index=idx),
                "model":    "fallback_mean",
                "metrics":  {"mae": 0, "rmse": 0, "mape": 0, "bias": 0,
                             "mean_actual": mean_val, "mean_forecast": mean_val},
            }
