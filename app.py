"""
app.py – AI Trend Analyst  v2.0
────────────────────────────────
A production-grade Streamlit dashboard for market trend analysis.

Pages
─────
  🏠 Home              – Overview, data upload, quick-start
  📈 Market Forecast   – Multi-model time-series forecasting
  📊 Stock Analysis    – Technical indicators, VCP, trend signals
  👥 Segmentation      – RFM + behavioural K-Means clustering
  💭 Sentiment         – Transformer-based text / news sentiment
  📰 News Pulse        – Live news headlines + bulk sentiment scan
  🌐 Economy           – Simulated macro-economic indicators (demo data)
  ⚙️  Settings          – Model parameters, export controls
"""

import io
import warnings

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta
from functools import partial
from plotly.subplots import make_subplots

warnings.filterwarnings("ignore")

# ── Project modules ──────────────────────────────────────────────────────────
from config import APP_TITLE, APP_VERSION, APP_ICON, COLORS
from data_collector import DataCollector
from forecasting_models import TimeSeriesForecaster
from clustering_analysis import CustomerSegmentation
from sentiment_analyzer import MarketSentimentAnalyzer
from utils.data_preprocessor import DataPreprocessor
from utils.visualization import create_trend_chart, create_cluster_visualization
from utils.logger import get_logger

logger = get_logger(__name__)

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=f"{APP_ICON} {APP_TITLE}",
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={"About": f"**{APP_TITLE}** v{APP_VERSION} – by Parag Pardhi"},
)

# ── Custom CSS (dark professional theme) ─────────────────────────────────────
st.markdown(
    f"""
    <style>
    /* ── Global ── */
    html, body, [class*="css"] {{
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }}
    .block-container {{ padding-top: 1.5rem; padding-bottom: 2rem; }}

    /* ── Header ── */
    .app-header {{
        background: linear-gradient(135deg, {COLORS["gradient_start"]}, {COLORS["gradient_end"]});
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        text-align: center;
    }}
    .app-header h1 {{ color: #fff; font-size: 2.6rem; font-weight: 800; margin: 0; }}
    .app-header p  {{ color: rgba(255,255,255,.80); margin: 0.4rem 0 0; font-size: 1rem; }}

    /* ── Metric cards ── */
    .metric-card {{
        background: {COLORS["surface"]};
        border-radius: 12px;
        padding: 1.25rem 1.5rem;
        border-left: 4px solid {COLORS["primary"]};
        margin-bottom: 1rem;
    }}
    .metric-card .label {{ color: {COLORS["muted"]}; font-size: .80rem; text-transform: uppercase; letter-spacing: .06em; }}
    .metric-card .value {{ color: {COLORS["text"]};  font-size: clamp(1.1rem, 2vw, 2rem); font-weight: 700; line-height: 1.1; }}
    .metric-card .delta {{ color: {COLORS["positive"]}; font-size: .85rem; }}
    .metric-card .delta.down {{ color: {COLORS["negative"]}; }}

    /* ── Status badges ── */
    .badge {{
        display: inline-block; padding: .25rem .75rem;
        border-radius: 999px; font-size: .78rem; font-weight: 600;
    }}
    .badge-green  {{ background: {COLORS["positive"]}22; color: {COLORS["positive"]}; }}
    .badge-red    {{ background: {COLORS["negative"]}22; color: {COLORS["negative"]}; }}
    .badge-yellow {{ background: {COLORS["neutral"]}22;  color: {COLORS["neutral"]}; }}
    .badge-blue   {{ background: {COLORS["primary"]}22;  color: {COLORS["primary"]}; }}

    /* ── Section headers ── */
    .section-header {{
        font-size: 1.4rem; font-weight: 700;
        color: {COLORS["primary"]};
        border-bottom: 2px solid {COLORS["primary"]}44;
        padding-bottom: .4rem; margin: 1.5rem 0 1rem;
    }}

    /* ── Info box ── */
    .info-box {{
        background: {COLORS["primary"]}15;
        border: 1px solid {COLORS["primary"]}44;
        border-radius: 10px;
        padding: 1rem 1.25rem;
        margin-bottom: 1rem;
    }}

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {{
        background: {COLORS["surface"]};
    }}
    [data-testid="stSidebar"] .stSelectbox label,
    [data-testid="stSidebar"] .stRadio label {{
        color: {COLORS["muted"]};
        font-size: .82rem;
        text-transform: uppercase;
        letter-spacing: .05em;
    }}
    [data-testid="stSidebar"] .stRadio label p {{
        color: {COLORS["text"]};
        font-size: .9rem;
        text-transform: none;
        letter-spacing: normal;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


# ── Session state initialisation ─────────────────────────────────────────────
def _init_state():
    defaults = {
        "data":              None,
        "stock_data":        None,
        "analysis_done":     False,
        "forecast_periods":  30,
        "n_clusters":        5,
        "selected_model":    "Prophet",
        "stock_symbol":      "AAPL",
        "time_period":       "1y",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

_init_state()


# ── Cached component loading ─────────────────────────────────────────────────
@st.cache_resource(show_spinner="🔄 Loading AI components …")
def _load_components():
    return (
        DataCollector(),
        TimeSeriesForecaster(),
        CustomerSegmentation(),
        MarketSentimentAnalyzer(),
        DataPreprocessor(),
    )

try:
    collector, forecaster, segmenter, sentiment_model, preprocessor = _load_components()
    _components_ok = True
except Exception as exc:
    st.error(f"❌ Failed to load AI components: {exc}")
    _components_ok = False
    st.stop()


# ── Sidebar navigation ────────────────────────────────────────────────────────
PAGES = [
    "🏠 Home",
    "📈 Market Forecast",
    "📊 Stock Analysis",
    "👥 Customer Segmentation",
    "💭 Sentiment Analysis",
    "📰 News Pulse",
    "🌐 Economy Dashboard",
    "⚙️  Settings & Export",
]

with st.sidebar:
    st.markdown(
        f"""
        <div style='text-align:center; padding: 0.5rem 0 1.5rem;'>
            <span style='font-size:2.5rem;'>{APP_ICON}</span>
            <p style='margin:0; font-weight:700; color:{COLORS["primary"]};'>{APP_TITLE}</p>
            <p style='margin:0; font-size:.72rem; color:{COLORS["muted"]};'>v{APP_VERSION}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.markdown(
        f"<p style='font-size:.72rem; color:{COLORS['muted']}; text-align:center;'>"
        f"Built by <b>Parag Pardhi</b></p>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Helpers
# ═══════════════════════════════════════════════════════════════════════════════

def _badge(text: str, kind: str = "blue") -> str:
    return f'<span class="badge badge-{kind}">{text}</span>'

def _section(title: str):
    st.markdown(f'<div class="section-header">{title}</div>', unsafe_allow_html=True)

def _metric_card(label: str, value: str, delta: str = "", col=None):
    html = f"""
    <div class="metric-card">
        <div class="label">{label}</div>
        <div class="value">{value}</div>
        {f'<div class="delta{" down" if delta.startswith("▼") else ""}">{delta}</div>' if delta else ''}
    </div>"""
    (col or st).markdown(html, unsafe_allow_html=True)

def _df_to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv().encode("utf-8")

def _trend_color(trend: str) -> str:
    return {"Bullish": "green", "Bearish": "red"}.get(trend, "yellow")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 1 – Home
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Home":
    st.markdown(
        f"""
        <div class="app-header">
            <h1>{APP_ICON} {APP_TITLE}</h1>
            <p>Forecasting · Customer segmentation · Sentiment · Stock indicators</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Feature cards ──
    cols = st.columns(4)
    features = [
        ("📈", "Forecasting",    "Prophet, ARIMA, XGBoost, Random Forest"),
        ("👥", "Segmentation",   "RFM analysis & behavioural K-Means"),
        ("💭", "Sentiment",      "Transformer NLP on text & news"),
        ("📊", "Technical TA",   "RSI, MACD, Bollinger Bands, VCP"),
    ]
    for col, (icon, title, desc) in zip(cols, features):
        with col:
            st.markdown(
                f"""
                <div class="info-box" style="text-align:center;">
                    <div style="font-size:2rem;">{icon}</div>
                    <b>{title}</b><br>
                    <small>{desc}</small>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Data upload ──
    _section("📁 Data Management")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("**Upload your CSV data**")
        uploaded = st.file_uploader(
            "Drop a CSV file here", type=["csv"],
            help="Sales, customer transactions, or any tabular market data.",
        )
        if uploaded:
            try:
                df = pd.read_csv(uploaded)
                st.success(f"✅ Loaded {df.shape[0]:,} rows × {df.shape[1]} columns")
                st.session_state.data = df
                with st.expander("Preview (first 5 rows)"):
                    st.dataframe(df.head(), use_container_width=True)
            except Exception as exc:
                st.error(f"Error reading file: {exc}")

    with c2:
        st.markdown("**Or use the built-in sample dataset**")
        if st.button("📊 Load Sample Retail Data", type="primary"):
            with st.spinner("Generating sample data …"):
                df = collector.load_sample_data()
                st.session_state.data = df
            st.success(f"✅ Sample dataset ready – {df.shape[0]:,} rows")
            with st.expander("Preview"):
                st.dataframe(df.head(), use_container_width=True)

    if st.session_state.data is not None:
        _section("📋 Dataset Summary")
        df = st.session_state.data
        qm = collector.validate_data_quality(df)

        q1, q2, q3, q4 = st.columns(4)
        _metric_card("Total Rows",       f"{qm['total_rows']:,}",    col=q1)
        _metric_card("Columns",          str(qm["total_columns"]),   col=q2)
        _metric_card("Missing Values",   f"{qm['missing_values']:,}", col=q3)
        _metric_card("Duplicate Rows",   str(qm["duplicate_rows"]),  col=q4)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 2 – Market Forecast
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📈 Market Forecast":
    _section("📈 Market Forecasting")

    if st.session_state.data is None:
        st.info("👆 Load a dataset on the Home page first, or use sample data below.")
        if st.button("Load Sample Data"):
            st.session_state.data = collector.load_sample_data()
            st.rerun()
        st.stop()

    df = st.session_state.data
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c.lower() != "id" and not c.lower().endswith("_id")]
    if not num_cols:
        st.error("No numeric columns found in the dataset.")
        st.stop()

    # ── Controls ──
    c1, c2, c3 = st.columns(3)
    target_col  = c1.selectbox("Target variable", num_cols, index=0)
    model_name  = c2.selectbox("Forecast model", ["Prophet", "ARIMA", "Random Forest", "XGBoost", "Linear"])
    periods     = c3.slider("Forecast horizon (days)", 7, 180, 30)

    include_seas = st.checkbox("Include seasonality (Prophet only)", value=True)

    # ── Date detection ──
    date_col = preprocessor._detect_date_column(df) if hasattr(preprocessor, "_detect_date_column") else None
    if date_col:
        ts = df.groupby(pd.to_datetime(df[date_col]).dt.normalize())[target_col].sum()
    elif isinstance(df.index, pd.DatetimeIndex):
        ts = df[target_col].dropna()
    else:
        ts = df[target_col].dropna()
        ts.index = pd.date_range(end=datetime.now(), periods=len(ts), freq="D")

    ts = ts.sort_index().asfreq("D").interpolate()

    if st.button("🚀 Run Forecast", type="primary"):
        with st.spinner(f"Running {model_name} model …"):
            try:
                forecast_fn = {
                    "Prophet":       partial(forecaster.prophet_forecast, include_seasonality=include_seas),
                    "ARIMA":         forecaster.arima_forecast,
                    "Random Forest": forecaster.random_forest_forecast,
                    "XGBoost":       forecaster.xgboost_forecast,
                    "Linear":        forecaster.linear_forecast,
                }[model_name]
                holdout = forecaster.holdout_metrics(forecast_fn, ts, periods)
                result  = forecast_fn(ts, periods=periods)
            except Exception as exc:
                st.error(f"Forecasting error: {exc}")
                st.stop()

        # ── Metrics row ──
        if str(result["model"]).startswith("fallback"):
            st.warning(f"{model_name} could not run, so this is a simple trend-line forecast instead.")
        if holdout:
            m, base = holdout["metrics"], holdout["baseline"]
            verdict = "beats" if m["mae"] < base["mae"] else "does not beat"
            st.caption(
                f"Tested on the last {holdout['days']} days, which the model did not see. "
                f"It {verdict} repeating the last known week (MAE {base['mae']:.2f})."
            )
        else:
            m = result["metrics"]
            st.caption("Errors are measured on the training data, so they understate real forecast error.")
        mc1, mc2, mc3, mc4 = st.columns(4)
        _metric_card("MAE",  f"{m['mae']:.2f}",  col=mc1)
        _metric_card("RMSE", f"{m['rmse']:.2f}", col=mc2)
        _metric_card("MAPE", f"{m['mape']:.2f}%", col=mc3)
        _metric_card("Bias", f"{m['bias']:.2f}", col=mc4)

        # ── Chart ──
        ci = result.get("confidence_intervals")
        fig = create_trend_chart(
            historical_data=ts,
            forecast_data=result["forecast"],
            title=f"{model_name} Forecast – {target_col} ({periods}d)",
            confidence_intervals=ci,
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── Insights ──
        _section("💡 Summary")
        for ins in forecaster.generate_insights(ts, result["forecast"]):
            st.markdown(f"- {ins}")

        # ── Model-specific extras ──
        if model_name == "ARIMA" and "aic" in result:
            st.info(f"ARIMA order: {result['order']}  |  AIC: {result['aic']:.1f}  |  BIC: {result['bic']:.1f}")
        if model_name == "Linear":
            st.info(f"Slope: {result['slope']:.4f}  |  R²: {result['r_squared']:.4f}")
        if "feature_importance" in result:
            fi = pd.Series(result["feature_importance"]).sort_values(ascending=False)
            fig_fi = px.bar(fi, title="Feature Importance (lag days)", labels={"value": "Importance", "index": "Lag"})
            st.plotly_chart(fig_fi, use_container_width=True)

        # ── Download ──
        csv = _df_to_csv(result["forecast"].reset_index().rename(columns={"index": "Date", 0: "Forecast"}))
        st.download_button("⬇️ Download Forecast CSV", csv, "forecast.csv", "text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 3 – Stock Analysis
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📊 Stock Analysis":
    _section("📊 Stock Technical Analysis")

    tab_global, tab_india = st.tabs(["🌍 Global Markets", "🇮🇳 Indian Markets (NSE)"])

    def _render_stock_analysis(symbol: str, period: str):
        with st.spinner(f"Fetching {symbol} ({period}) …"):
            data = collector.get_stock_data(symbol, period)
        if data is None or data.empty:
            st.error(f"No data returned for {symbol}.")
            return

        st.session_state.stock_data = data
        if data.attrs.get("synthetic"):
            st.warning(f"⚠️ Live data for {symbol} is unavailable. These prices are randomly generated, not real.")
        currency = "₹" if collector.resolve_symbol(symbol).endswith((".NS", ".BO")) else "$"

        # ── KPI row ──
        price      = data["Close"].iloc[-1]
        prev_price = data["Close"].iloc[-2]
        chg        = price - prev_price
        chg_pct    = chg / prev_price * 100
        trend      = data.get("Trend", pd.Series(["Neutral"])).iloc[-1]
        vcp        = bool(data.get("VCP_Signal", pd.Series([False])).iloc[-1])

        k1, k2, k3, k4, k5 = st.columns(5)
        _metric_card("Price",  f"{currency}{price:.2f}", f"{'▲' if chg>0 else '▼'} {chg_pct:.2f}%", k1)
        _metric_card("RSI",    f"{data['RSI'].iloc[-1]:.1f}" if "RSI" in data else "N/A",     col=k2)
        _metric_card("Trend",  trend,                                                          col=k3)
        _metric_card("VCP",    "🟢 Active" if vcp else "⚪ None",                              col=k4)
        _metric_card("ATR",    f"{data['ATR'].iloc[-1]:.2f}" if "ATR" in data else "N/A",     col=k5)

        # ── Candlestick + Volume ──
        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            row_heights=[0.55, 0.25, 0.20],
            subplot_titles=["Price & MAs", "Volume", "RSI"],
        )

        fig.add_trace(go.Candlestick(
            x=data.index, open=data["Open"], high=data["High"],
            low=data["Low"], close=data["Close"], name="OHLC",
            increasing_line_color=COLORS["positive"],
            decreasing_line_color=COLORS["negative"],
        ), row=1, col=1)

        for ma, color in [("MA_20", COLORS["primary"]), ("MA_50", COLORS["neutral"])]:
            if ma in data.columns:
                fig.add_trace(go.Scatter(
                    x=data.index, y=data[ma], mode="lines",
                    name=ma, line=dict(color=color, width=1.5),
                ), row=1, col=1)

        # Bollinger Bands
        if "BB_Upper" in data.columns:
            fig.add_trace(go.Scatter(
                x=data.index, y=data["BB_Upper"],
                mode="lines", name="BB Upper",
                line=dict(color=COLORS["muted"], width=1, dash="dot"),
                showlegend=False,
            ), row=1, col=1)
            fig.add_trace(go.Scatter(
                x=data.index, y=data["BB_Lower"],
                mode="lines", name="BB Band",
                fill="tonexty",
                fillcolor="rgba(139, 143, 168, 0.13)",
                line=dict(color=COLORS["muted"], width=1, dash="dot"),
            ), row=1, col=1)

        # Volume
        colors_vol = [COLORS["positive"] if c >= o else COLORS["negative"]
                      for c, o in zip(data["Close"], data["Open"])]
        fig.add_trace(go.Bar(
            x=data.index, y=data["Volume"], name="Volume",
            marker_color=colors_vol,
        ), row=2, col=1)

        # RSI
        if "RSI" in data.columns:
            fig.add_trace(go.Scatter(
                x=data.index, y=data["RSI"], mode="lines",
                name="RSI", line=dict(color=COLORS["secondary"], width=1.5),
            ), row=3, col=1)
            for level, color in [(70, COLORS["negative"]), (30, COLORS["positive"])]:
                fig.add_hline(y=level, line_dash="dash", line_color=color, row=3, col=1)

        fig.update_layout(
            title=f"{symbol} – Technical Analysis",
            height=700, xaxis_rangeslider_visible=False,
            legend=dict(orientation="h", y=1.02),
            showlegend=True,
        )
        st.plotly_chart(fig, use_container_width=True)

        # ── MACD ──
        if "MACD" in data.columns:
            with st.expander("📉 MACD Chart"):
                fig_macd = go.Figure()
                fig_macd.add_trace(go.Scatter(x=data.index, y=data["MACD"], name="MACD", line=dict(color=COLORS["primary"])))
                fig_macd.add_trace(go.Scatter(x=data.index, y=data["MACD_Signal"], name="Signal", line=dict(color=COLORS["neutral"])))
                fig_macd.add_trace(go.Bar(x=data.index, y=data["MACD_Hist"], name="Histogram",
                                          marker_color=[COLORS["positive"] if v >= 0 else COLORS["negative"]
                                                        for v in data["MACD_Hist"].fillna(0)]))
                fig_macd.update_layout(title="MACD", height=350)
                st.plotly_chart(fig_macd, use_container_width=True)

        # ── Download ──
        st.download_button("⬇️ Export Stock Data CSV", _df_to_csv(data), f"{symbol}_data.csv", "text/csv")

    with tab_global:
        c1, c2, c3 = st.columns([2, 1, 1])
        sym  = c1.text_input("Stock symbol", value="AAPL", help="AAPL, MSFT, GOOGL …")
        q    = c1.text_input("Search", placeholder="company name …")
        if q:
            hits = collector.search_stocks(q)
            if hits:
                sel = c1.selectbox("Results", hits, format_func=lambda x: f"{x['name']} ({x['symbol']})")
                sym = sel["symbol"]
        per = c2.selectbox("Period", ["1mo","3mo","6mo","1y","2y","5y"], index=3)
        if st.button("🔍 Analyse", type="primary", key="global_analyse"):
            _render_stock_analysis(sym, per)

    with tab_india:
        from config import INDIAN_STOCKS
        c1, c2 = st.columns([2, 1])
        nse_sym = c1.selectbox("NSE Stock", list(INDIAN_STOCKS.keys()), index=0)
        ind_per = c2.selectbox("Period", ["1mo","3mo","6mo","1y","2y"], index=3, key="ind_period")
        if st.button("🔍 Analyse NSE Stock", type="primary", key="india_analyse"):
            _render_stock_analysis(nse_sym, ind_per)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 4 – Customer Segmentation
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "👥 Customer Segmentation":
    _section("👥 Customer Segmentation")

    if st.session_state.data is None:
        st.info("👆 Load a dataset on the Home page first.")
        st.stop()

    df = st.session_state.data
    c1, c2 = st.columns(2)
    n_clusters = c1.slider("Number of clusters", 2, 10, 5)
    method     = c2.selectbox("Method", ["RFM Analysis", "Behavioural Clustering"])

    cols = []
    if method == "Behavioural Clustering":
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cols = st.multiselect("Features", num_cols, default=num_cols[:3])

    if st.button("🚀 Run Segmentation", type="primary"):
        with st.spinner("Clustering …"):
            try:
                if method == "RFM Analysis":
                    result = segmenter.rfm_analysis(df, n_clusters=n_clusters)
                else:
                    result = segmenter.behavioral_clustering(df[cols] if cols else df, n_clusters=n_clusters)
            except Exception as exc:
                st.error(f"Segmentation error: {exc}")
                st.stop()

        seg_data = result.get("data", df)
        metrics  = result.get("metrics", {})

        # ── Metrics ──
        m1, m2, m3 = st.columns(3)
        _metric_card("Silhouette Score",  f"{metrics.get('silhouette_score', 0):.3f}", col=m1)
        _metric_card("Calinski-Harabasz", f"{metrics.get('calinski_harabasz_score', 0):.1f}", col=m2)
        _metric_card("Davies-Bouldin",    f"{metrics.get('davies_bouldin_score', 0):.3f}", col=m3)

        # ── Cluster viz ──
        if "labels" in result:
            fig_cls = create_cluster_visualization(
                seg_data.select_dtypes(include=[np.number]),
                result["labels"],
            )
            st.plotly_chart(fig_cls, use_container_width=True)

        # ── Cluster distribution ──
        if "Cluster" in seg_data.columns:
            dist = seg_data["Cluster"].value_counts().reset_index()
            dist.columns = ["Cluster", "Count"]
            fig_d = px.pie(dist, names="Cluster", values="Count", title="Cluster Distribution",
                           color_discrete_sequence=px.colors.qualitative.Bold)
            st.plotly_chart(fig_d, use_container_width=True)

        # ── Segment descriptions ──
        if "segment_descriptions" in result:
            _section("📋 Segment Profiles")
            for seg, desc in result["segment_descriptions"].items():
                with st.expander(f"Cluster {seg}"):
                    st.write(desc)

        # ── Download ──
        st.download_button("⬇️ Export Segmented Data", _df_to_csv(seg_data), "segments.csv", "text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 5 – Sentiment Analysis
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "💭 Sentiment Analysis":
    _section("💭 Sentiment Analysis")

    tab_single, tab_bulk = st.tabs(["Single Text", "Bulk Texts"])

    with tab_single:
        user_text = st.text_area(
            "Enter text to analyse",
            height=120,
            placeholder="e.g. 'Reliance Industries Q4 results beat estimates by a wide margin …'",
        )
        context   = st.selectbox("Market context", ["stock", "retail", "crypto", "forex", "general"])

        if st.button("🔍 Analyse Sentiment", type="primary") and user_text.strip():
            with st.spinner("Running NLP model …"):
                result = sentiment_model.analyze_text(user_text)

            # ── Results ──
            sent = result["sentiment"]
            conf = result["confidence"]
            kind = "green" if sent == "POSITIVE" else "red" if sent == "NEGATIVE" else "yellow"

            r1, r2, r3 = st.columns(3)
            r1.markdown(f"**Sentiment**  \n{_badge(sent, kind)}", unsafe_allow_html=True)
            r2.metric("Confidence", f"{conf:.1%}")
            r3.metric("Processing", f"{result['processing_time']:.3f}s")

            st.progress(conf, text=f"{conf:.1%} confidence")

            if "scores" in result and isinstance(result["scores"], dict):
                scores_df = pd.DataFrame(result["scores"].items(), columns=["Label", "Score"])
                fig = px.bar(scores_df, x="Label", y="Score", color="Label",
                             color_discrete_map={
                                 "POSITIVE": COLORS["positive"],
                                 "NEGATIVE": COLORS["negative"],
                                 "NEUTRAL":  COLORS["neutral"],
                             }, title="Score Distribution")
                st.plotly_chart(fig, use_container_width=True)

            with st.expander("🔎 Explanation"):
                st.markdown(sentiment_model.explain_sentiment(user_text, result))

            st.caption(f"Model: `{result['model_used']}`")

    with tab_bulk:
        bulk_input = st.text_area(
            "One text per line",
            height=200,
            placeholder="Apple earnings beat expectations\nFed raises rates by 50 bps\nGDP growth falls below forecast …",
        )
        if st.button("🚀 Analyse All", type="primary") and bulk_input.strip():
            texts = [t.strip() for t in bulk_input.strip().splitlines() if t.strip()]
            with st.spinner(f"Analysing {len(texts)} texts …"):
                agg = sentiment_model.analyze_market_sentiment(texts)

            dist = agg["sentiment_distribution"]
            b1, b2, b3, b4 = st.columns(4)
            _metric_card("Overall",  agg["overall_sentiment"],              col=b1)
            _metric_card("Positive", f"{dist['positive']:.1%}",             col=b2)
            _metric_card("Negative", f"{dist['negative']:.1%}",             col=b3)
            _metric_card("Avg Conf", f"{agg['average_confidence']:.1%}",    col=b4)

            fig_dist = px.pie(
                names=["Positive","Negative","Neutral"],
                values=[dist["positive"], dist["negative"], dist["neutral"]],
                color_discrete_map={
                    "Positive": COLORS["positive"],
                    "Negative": COLORS["negative"],
                    "Neutral":  COLORS["neutral"],
                },
                title="Bulk Sentiment Distribution",
            )
            st.plotly_chart(fig_dist, use_container_width=True)

            _section("💡 Market Insights")
            for ins in agg.get("insights", []):
                st.markdown(f"- {ins}")

            # ── Detail table ──
            if agg.get("individual_results"):
                rows = [
                    {"Text": r["text"][:80], "Sentiment": r["sentiment"], "Confidence": f"{r['confidence']:.2%}"}
                    for r in agg["individual_results"]
                ]
                st.dataframe(pd.DataFrame(rows), use_container_width=True)


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 6 – News Pulse
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "📰 News Pulse":
    _section("📰 News Pulse")

    c1, c2 = st.columns([3, 1])
    query   = c1.text_input("Search topic / company", value="Nifty 50")
    limit   = c2.slider("Headlines", 5, 20, 10)

    if st.button("📡 Fetch & Analyse", type="primary"):
        with st.spinner("Fetching news …"):
            articles = collector.get_news_headlines(query, limit=limit)

        if not articles:
            st.warning("No news found.")
            st.stop()

        if all(a["source"] == "Sample" for a in articles):
            st.warning("⚠️ These are made-up sample headlines, not real news. Set NEWS_API_KEY for live headlines.")

        texts = [f"{a['title']}. {a.get('description','')}" for a in articles]

        with st.spinner("Running NLP on headlines …"):
            agg = sentiment_model.analyze_market_sentiment(texts, market_context="stock")

        dist = agg["sentiment_distribution"]
        n1, n2, n3, n4 = st.columns(4)
        _metric_card("Market Mood", agg["overall_sentiment"],       col=n1)
        _metric_card("Positive",    f"{dist['positive']:.1%}",       col=n2)
        _metric_card("Negative",    f"{dist['negative']:.1%}",       col=n3)
        _metric_card("Neutral",     f"{dist['neutral']:.1%}",        col=n4)

        fig_bar = px.bar(
            x=["Positive","Negative","Neutral"],
            y=[dist["positive"], dist["negative"], dist["neutral"]],
            color=["Positive","Negative","Neutral"],
            color_discrete_map={
                "Positive": COLORS["positive"],
                "Negative": COLORS["negative"],
                "Neutral":  COLORS["neutral"],
            },
            title=f"Sentiment Distribution – '{query}' news",
            labels={"x": "Sentiment", "y": "Ratio"},
        )
        st.plotly_chart(fig_bar, use_container_width=True)

        _section("📋 Headlines")
        for art, res in zip(articles, agg["individual_results"]):
            sent = res["sentiment"]
            icon = "🟢" if sent == "POSITIVE" else "🔴" if sent == "NEGATIVE" else "🟡"
            conf = res["confidence"]
            with st.container():
                st.markdown(
                    f"{icon} **{art['title']}**  "
                    f"{_badge(sent, 'green' if sent=='POSITIVE' else 'red' if sent=='NEGATIVE' else 'yellow')} "
                    f"{_badge(f'{conf:.0%}', 'blue')}",
                    unsafe_allow_html=True,
                )
                if art.get("description"):
                    st.caption(art["description"][:150])
                if art.get("url") and art["url"] != "#":
                    st.markdown(f"[Read more →]({art['url']})")
                st.divider()

        _section("💡 Insights")
        for ins in agg.get("insights", []):
            st.markdown(f"- {ins}")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 7 – Economy Dashboard
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "🌐 Economy Dashboard":
    _section("🌐 Macro-Economic Dashboard (simulated data)")
    st.warning("⚠️ These figures are randomly generated to demonstrate the dashboard. They are not real statistics.")

    c1, c2 = st.columns(2)
    country = c1.selectbox("Country", ["India","US","UK","Germany","Japan"])
    chart_t = c2.selectbox("Chart type", ["Line","Area","Bar"])

    eco = collector.get_economic_indicators(country)

    if eco.empty:
        st.error("Could not load economic data.")
        st.stop()

    # ── Sparklines ──
    cols = st.columns(len(eco.columns))
    for col, indicator in zip(cols, eco.columns):
        latest = eco[indicator].iloc[-1]
        prior  = eco[indicator].iloc[-2]
        delta  = latest - prior
        col.metric(indicator.replace("_", " "), f"{latest:.2f}", f"{delta:+.2f}")

    # ── Main chart ──
    fig = go.Figure()
    for indicator in eco.columns:
        if chart_t == "Area":
            fig.add_trace(go.Scatter(x=eco.index, y=eco[indicator], fill="tonexty", name=indicator))
        elif chart_t == "Bar":
            fig.add_trace(go.Bar(x=eco.index, y=eco[indicator], name=indicator))
        else:
            fig.add_trace(go.Scatter(x=eco.index, y=eco[indicator], mode="lines", name=indicator))

    fig.update_layout(title=f"{country} Economic Indicators (simulated)", height=450, hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)

    # ── Correlation heatmap ──
    with st.expander("🔗 Correlation Heatmap"):
        corr = eco.corr()
        fig_h = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r",
                          title="Indicator Correlation Matrix", aspect="auto")
        st.plotly_chart(fig_h, use_container_width=True)

    st.download_button("⬇️ Export Indicators CSV", _df_to_csv(eco.reset_index()), f"{country}_economy_simulated.csv", "text/csv")


# ═══════════════════════════════════════════════════════════════════════════════
# PAGE 8 – Settings & Export
# ═══════════════════════════════════════════════════════════════════════════════
elif page == "⚙️  Settings & Export":
    _section("⚙️ Settings & Export")

    st.markdown("### 🤖 Model Configuration")
    c1, c2 = st.columns(2)
    with c1:
        st.number_input("Default Forecast Periods (days)", 7, 365, 30, key="forecast_periods")
        st.slider("Default Clusters", 2, 10, 5, key="n_clusters")
    with c2:
        st.selectbox("Default Forecast Model", ["Prophet","ARIMA","Random Forest","XGBoost","Linear"], key="selected_model")
        st.text_input("Default Stock Symbol", value="AAPL", key="stock_symbol")

    st.markdown("---")
    st.markdown("### 📥 Data Export")

    if st.session_state.data is not None:
        st.download_button(
            "⬇️ Export Loaded Dataset (CSV)",
            _df_to_csv(st.session_state.data),
            "loaded_data.csv", "text/csv",
        )
    if st.session_state.stock_data is not None:
        st.download_button(
            "⬇️ Export Stock Data (CSV)",
            _df_to_csv(st.session_state.stock_data),
            "stock_data.csv", "text/csv",
        )

    st.markdown("---")
    st.markdown("### ℹ️ System Information")
    info = {
        "App Version":  APP_VERSION,
        "Sentiment Model": sentiment_model.model_name,
        "Python": __import__("sys").version.split()[0],
        "Pandas": pd.__version__,
        "NumPy":  np.__version__,
    }
    for k, v in info.items():
        st.code(f"{k}: {v}")

    if st.button("🗑️ Clear All Session Data", type="secondary"):
        for key in ["data", "stock_data", "analysis_done"]:
            st.session_state[key] = None if key != "analysis_done" else False
        st.success("Session cleared.")
        st.rerun()
