import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.graph_objects as go

st.set_page_config(page_title="Rating Forecast", page_icon="📈", layout="wide")
st.title("📈 Rating Forecast")
st.caption("Forecasts your rapid rating over the next N games using ARIMA, with 90% conformal prediction intervals.")

# ── LOAD ARTIFACTS ──────────────────────────────────────────────────────
@st.cache_resource
def load_forecast_artifacts():
    _model = joblib.load("rating_forecast_model.pkl")
    with open("conformal_offsets.json") as f:
        _offsets = json.load(f)
    _series = pd.read_csv("rating_series.csv")['my_rating']
    return _model, _offsets, _series

model, offsets, rating_trimmed = load_forecast_artifacts()
lower_q = offsets['lower_q']
upper_q = offsets['upper_q']

# ── USER INPUT ───────────────────────────────────────────────────────────
n_steps = st.slider("Games to forecast ahead", min_value=5, max_value=50, value=30, step=5)

# ── FORECAST ─────────────────────────────────────────────────────────────
forecast = model.forecast(steps=n_steps)
future_lower = forecast + lower_q
future_upper = forecast + upper_q

# ── PLOT ─────────────────────────────────────────────────────────────────
recent_history = rating_trimmed.iloc[-100:]
future_index = list(range(len(rating_trimmed), len(rating_trimmed) + n_steps))

fig = go.Figure()
fig.add_trace(go.Scatter(
    x=list(recent_history.index), y=recent_history.values,
    mode='lines', name='Recent history', line=dict(color='#1f77b4')
))
fig.add_trace(go.Scatter(
    x=future_index, y=forecast.values,
    mode='lines', name='Forecast', line=dict(color='orange')
))
fig.add_trace(go.Scatter(
    x=future_index + future_index[::-1],
    y=list(future_upper.values) + list(future_lower.values[::-1]),
    fill='toself', fillcolor='rgba(255,165,0,0.2)',
    line=dict(color='rgba(255,255,255,0)'),
    name='90% conformal interval', hoverinfo='skip'
))

fig.update_layout(xaxis_title="Game number", yaxis_title="Rating", height=500)
st.plotly_chart(fig, use_container_width=True)

# ── SUMMARY METRICS ────────────────────────────────────────────────────
col1, col2, col3 = st.columns(3)
col1.metric("Current Rating", int(rating_trimmed.iloc[-1]))
col2.metric(f"Predicted Rating (+{n_steps} games)", int(forecast.iloc[-1]))
col3.metric("90% Interval Width", f"±{(upper_q - lower_q) / 2:.0f}")

st.caption(
    "Model: ARIMA(1,1,1), fit on rapid games only, trimmed of the first "
    "~200 provisional-rating games. Prediction intervals built via "
    "conformal prediction on walk-forward validation residuals (not "
    "ARIMA's default Gaussian intervals), since residual analysis showed "
    "non-normal, fat-tailed errors. Empirical coverage validated at 89.7% "
    "against a 90% target during walk-forward testing."
)