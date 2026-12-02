🔗 **[Live App](https://chess-dashboard-improved-kxcyh9pakbckwjs9u7bpfm.streamlit.app/)**

*The free app sleeps when nobody has used it for a while. If you see a wake-up screen, click the button and give it about 30 seconds.*

# ♟️ Chess Performance Dashboard + ML Win Predictor & Rating Forecaster

An end-to-end analytics and machine learning project built on my own Chess.com game history (~3,800 games, 2023–2026). The project has three parts:

1. **Analytics Dashboard** — interactive exploration of win rate, openings, opponent strength, accuracy trends, and time patterns.
2. **Win Probability Predictor** — a pre-game classifier estimating win probability from rating, color, time control, and opening.
3. **Rating Forecaster** — an ARIMA time-series model forecasting future rapid rating, with prediction intervals built via conformal prediction instead of default Gaussian confidence intervals.

Built with Python, scikit-learn, statsmodels, and Streamlit.

---

## Screenshots

<!-- Add screenshots here, e.g. -->
<img width="1445" height="688" alt="Screenshot_8-8-2026_21324_chess-dashboard-improved-kxcyh9pakbckwjs9u7bpfm streamlit app" src="https://github.com/user-attachments/assets/80bdb898-876e-48f6-b8c2-07980dc0b972" />

<img width="1491" height="891" alt="Screenshot_8-8-2026_21223_chess-dashboard-improved-kxcyh9pakbckwjs9u7bpfm streamlit app" src="https://github.com/user-attachments/assets/1524f430-dd12-4ac8-904f-d4840b5f0f2c" />

<img width="1437" height="891" alt="Screenshot_8-8-2026_21311_chess-dashboard-improved-kxcyh9pakbckwjs9u7bpfm streamlit app" src="https://github.com/user-attachments/assets/6b6a206f-e9f0-4eab-840f-2a665ab28818" />


---

## Project Structure

```
chess-dashboard/
├── app.py                          # Main analytics dashboard
├── pages/
│   ├── 2_Win_Predictor.py          # ML win probability page
│   └── 3_Rating_Forecast.py        # ARIMA rating forecast page
├── train_model.ipynb               # Win predictor: training, evaluation, calibration
├── forecast_rating.ipynb           # Rating forecaster: ARIMA, walk-forward validation, conformal intervals
├── fetch_games.ipynb               # Pulls raw game data from Chess.com API
├── chess_games.csv                 # Game history dataset
├── win_predictor_model.pkl         # Calibrated Gradient Boosting pipeline
├── top_openings.json               # Top-20 openings used for dropdown + bucketing
├── rating_forecast_model.pkl       # Fitted ARIMA(1,1,1) model
├── conformal_offsets.json          # Empirical residual quantiles for prediction intervals
├── rating_series.csv               # Trimmed rating series used by the forecast page
└── requirements.txt
```

---

## Running Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard defaults to the included `chess_games.csv`, or you can upload your own Chess.com export from the sidebar.

---

## Part 1: Win Probability Predictor

**Problem framing:** predict win probability *before* a game starts, using only information available pre-game.

### Avoiding data leakage
The raw dataset includes an `accuracy` column computed by Chess.com's engine *after* the game — using it would leak post-game information into a pre-game prediction and produce artificially inflated accuracy. It was deliberately excluded. Features used:

- `rating_diff` (my_rating − opp_rating) — the strongest predictor
- `my_rating`
- `color` (white/black)
- `time_class` (rapid/blitz/bullet/daily)
- `opening_bucketed`

### Handling high-cardinality openings
The `opening` column had **724 unique values**, most played only a handful of times — one-hot encoding all of them would mean the model memorizes noise from single-game categories. Bucketed to the **top 20 openings + "Other"**, reducing this to 21 meaningful categories.

### Train/test split
Because the data spans ~3 years with visible rating drift, a random split would let the model implicitly "see the future" through correlated rating ranges. Used a **chronological split** instead — trained on earlier games, tested on the most recent ~20%.

### Model comparison

| Model               | Accuracy | ROC-AUC |
|----------------------|----------|---------|
| Logistic Regression  | 0.729    | 0.791   |
| Decision Tree         | 0.751    | 0.803   |
| Random Forest         | 0.767    | 0.827   |
| Gradient Boosting     | 0.763    | **0.838** |

**Gradient Boosting** was selected — the app displays a *probability*, not just a win/loss label, so ROC-AUC and calibration quality matter more than accuracy at one arbitrary threshold.

### Calibration
The raw model was overconfident at low predicted probabilities (e.g. predicting ~25% when the actual win rate was closer to 11–24%). Applied `CalibratedClassifierCV` (isotonic regression, 5-fold CV) to correct this, at a negligible cost to accuracy/AUC (0.763→0.761, 0.838→0.833).

---

## Part 2: Rating Forecaster (ARIMA + Conformal Prediction)

**Series:** rapid games only (3,313 of 3,797 total — by far the most-played format), indexed by **game sequence number rather than calendar date**, since rating only changes on games played.

### Trimming the provisional period
The first ~200 games showed a steep, highly volatile climb (530 → ~1450) — Chess.com's provisional rating period, which moves aggressively per-game until a player's level is established. This segment has visibly higher variance than the rest of the series and was excluded to avoid biasing the model toward a transient phase.

### Stationarity & order selection
- ADF test on the trimmed series: p = 0.49 → non-stationary, confirming the visible upward trend.
- After first-differencing: p ≈ 0.0 → stationary. **d = 1**.
- ACF/PACF both cut off sharply after lag 1, suggesting a low-order ARMA(1,1) process.
- Grid-searched (p, q) ∈ [0,3] by AIC/BIC: AIC preferred (2,1,3), but BIC (which penalizes complexity more) preferred **(1,1,1)** — matching the ACF/PACF read. Selected **ARIMA(1,1,1)** for parsimony.
- Both AR(1) (0.563) and MA(1) (−0.745) coefficients significant at p < 0.001.

### Walk-forward validation
Refit the model at each of 623 steps (final 20% of the series), producing genuine one-step-ahead forecasts on unseen data.

- **Walk-forward RMSE: 11.16** (vs. in-sample √σ² ≈ 11.8 — confirms the model isn't overfit)
- **Walk-forward MAE: 8.83**

### Conformal prediction intervals
Residuals were confirmed non-normal (Jarque-Bera p ≈ 0.0; skew 0.47, kurtosis 5.30 — fat-tailed and mildly bimodal), which would break ARIMA's default Gaussian confidence intervals. Instead, built a 90% prediction interval directly from the **empirical quantiles of the walk-forward residuals**:

- Lower offset (5th percentile): −14.33
- Upper offset (95th percentile): +15.68 *(asymmetric, consistent with the right skew)*

**Validation: 89.7% empirical coverage against a 90% target** — confirming the conformal approach delivers correctly calibrated intervals despite the non-normal residual distribution.

*Known limitation:* the forecast band is constant-width across the forecast horizon, since it applies uniform one-step-ahead residual quantiles. A stricter version would widen the interval with horizon (via simulated paths or horizon-specific quantiles).

---

## Tech Stack

`Python` · `pandas` · `scikit-learn` · `statsmodels` · `Streamlit` · `Plotly` · `joblib`

---

## Possible Extensions

- Multi-step conformal intervals that widen with forecast horizon
- Separate rating forecasts per time control (blitz, bullet, daily)
- In-game (move-by-move) win probability using position/accuracy data
- Strict split-conformal calibration (separate calibration/test chunks rather than reusing the full walk-forward set for both)
