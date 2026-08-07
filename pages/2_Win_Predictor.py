import streamlit as st
import pandas as pd
import joblib
import json

st.set_page_config(page_title="Win Predictor", page_icon="🔮", layout="wide")
st.title("🔮 Win Probability Predictor")
st.caption("Predicts your win probability for a chess game before it starts, based on rating, color, time control, and opening.")

# ── LOAD ARTIFACTS ──────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model = joblib.load("win_predictor_model.pkl")
    with open("top_openings.json") as f:
        top_openings = json.load(f)
    return model, top_openings

model, top_openings = load_artifacts()

# ── USER INPUT ───────────────────────────────────────────────────────────
col1, col2 = st.columns(2)

with col1:
    my_rating = st.slider("Your Rating", min_value=400, max_value=2400, value=1650, step=10)
    opp_rating = st.slider("Opponent Rating", min_value=400, max_value=2400, value=1600, step=10)
    color = st.selectbox("Color", ["white", "black"])

with col2:
    time_class = st.selectbox("Time Control", ["rapid", "blitz", "bullet", "daily"])
    opening_options = sorted(top_openings) + ["Other"]
    opening_bucketed = st.selectbox("Opening", opening_options)

# ── BUILD INPUT ROW ──────────────────────────────────────────────────────
rating_diff = my_rating - opp_rating

input_df = pd.DataFrame([{
    "rating_diff": rating_diff,
    "my_rating": my_rating,
    "color": color,
    "time_class": time_class,
    "opening_bucketed": opening_bucketed
}])

# ── PREDICT ──────────────────────────────────────────────────────────────
win_proba = model.predict_proba(input_df)[0][1]

# ── DISPLAY ──────────────────────────────────────────────────────────────
st.header("Prediction")

c1, c2 = st.columns([1, 2])
with c1:
    st.metric("Win Probability", f"{win_proba:.1%}")
    st.metric("Rating Difference", f"{rating_diff:+d}")

with c2:
    st.progress(win_proba)
    if win_proba >= 0.6:
        st.success("Favored to win based on pre-game factors.")
    elif win_proba <= 0.4:
        st.warning("Underdog based on pre-game factors.")
    else:
        st.info("Roughly a coin-flip based on pre-game factors.")

st.caption(
    "Model: Gradient Boosting (isotonic-calibrated). Trained only on "
    "pre-game features (rating difference, color, time control, opening) — "
    "post-game features like accuracy were deliberately excluded to avoid "
    "data leakage."
)