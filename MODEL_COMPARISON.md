# Simple Working & Comparison of All Forecasting Models

This document explains **how each model in this repository works** in simple terms, how they differ on [combined_output.csv](file:///d:/Avalanche%20research/Main/combined_output.csv) (Train: `2020–2024`, Test: `2025`, 6 meteorological features), and when to use each.

---

## 1. How Each Model Works (Simple Overview)

### 1. Univariate Prophet ([run_prophet.py](file:///d:/Avalanche%20research/Main/simple_prophet/run_prophet.py))
- **Core Idea**: Fits a **separate curve** to each weather variable using only the calendar date $t$.
- **Formula**: $\hat{y}_t = \text{Trend}(t) + \text{Yearly Seasonality}(t) + \text{Weekly Seasonality}(t)$.
- **How it predicts**: Once fitted, it plugs any future date into the learned curve—no past weather values (`y_{t-1}`) are used.
- **Strength**: Zero error compounding over long horizons (365 days); clean seasonal baseline and uncertainty intervals.
- **Weakness**: Blind to yesterday's weather and cross-variable interactions (e.g., cannot react to a sudden cold front or snowfall).

### 2. NeuralProphet ([run_forcast.py](file:///d:/Avalanche%20research/Main/neural_prophet/run_forcast.py))
- **Core Idea**: PyTorch-based successor to Prophet that adds **AR-Net (autoregression on past lags)** and **exogenous regressors** on top of Trend + Yearly Seasonality.
- **How it predicts**: Combines a deterministic trend/seasonality backbone with neural weights on the last `n_lags=7` days of the target variable and the other 5 weather features.
- **Strength**: Captures both seasonal cycles and short-term autoregressive dynamics per target.
- **Weakness**: Models one target variable at a time (requires training 6 separate models) and, when `n_lags > 0`, requires lagged observations/regressors during evaluation.

### 3. Vector Autoregression — VAR / VARX ([run_var.py](file:///d:/Avalanche%20research/Main/VAR/run_var.py))
- **Core Idea**: **One linear system** where *every* weather variable today is a weighted linear combination of the past `p=6` days of **all 6 variables** plus 2 yearly Fourier seasonal terms (`sin`/`cos`).
- **How it predicts**:
  - **1-Step-Ahead**: Uses the actual last 6 days of all 6 variables to predict tomorrow.
  - **Multi-Step**: Feeds its own predictions back in recursively day after day.
- **Strength**: Fastest to train (< 1s), highest **1-day-ahead** accuracy, and provides econometric interpretability (Granger causality, IRF, FEVD).
- **Weakness**: Recursive multi-step predictions accumulate errors over multiple days (especially for intermittent variables like snowfall).

### 4. Multi-Target RNN — LSTM & GRU ([run_rnn.py](file:///d:/Avalanche%20research/Main/RNN/run_rnn.py))
- **Core Idea**: A 2-layer stacked **Recurrent Neural Network** (`LSTM` or `GRU`) that reads the past `14` days of all 6 variables (+ yearly `sin`/`cos` day-of-year) into a hidden memory state, then outputs **all 6 variables for all 7 future days in one shot** (direct multi-horizon output).
- **LSTM vs. GRU**:
  - **LSTM** has both a hidden state and a long-term cell state (3 gates), making it stronger for slow-moving cumulative variables like `snow_depth_daily`.
  - **GRU** has a simpler 2-gate update/reset mechanism, generalizing slightly better on 7-day temperature, humidity, and radiation.
- **Strength**: No recursive feedback loop during 7-day prediction (all 7 days are predicted directly in parallel).
- **Weakness**: Needs more data to match VAR's sharp 1-day linear precision and acts as a black box.

### 5. Seq2Seq with Bahdanau Attention ([run_seq2seq.py](file:///d:/Avalanche%20research/Main/Seq2Seq/run_seq2seq.py))
- **Core Idea**: An **Encoder–Decoder** GRU architecture:
  1. **Encoder** reads the past 14 days and keeps all 14 daily hidden states.
  2. **Attention** lets the decoder look back and weight *which* of the 14 past days matter most for each future day.
  3. **Decoder** steps forward from Day `+1` to Day `+7` autoregressively, using its previous prediction, the attention context, and the known future day-of-year `sin`/`cos`.
- **Strength**: Attention improves **1-day-ahead** accuracy over plain LSTM/GRU on 5 of 6 variables (especially `snowfall_daily` and `solar_radiation_downwards_daily`).
- **Weakness**: Because the decoder feeds its own predictions back in for Days `2–7`, slight drift accumulates compared to plain GRU's direct 7-day output.

### 6. Hybrid NeuralProphet + VAR ([run_hybrid.py](file:///d:/Avalanche%20research/Main/Hybrid_NP_VAR/run_hybrid.py))
- **Core Idea**: **Divide and conquer** — split the time series into a deterministic long-range backbone and stationary short-term weather shocks:
  1. **Stage A (NeuralProphet, `n_lags=0`)**: Predicts smooth Trend + Seasonality (zero recursive error).
  2. **Stage B (Residuals)**: Subtracts the backbone ($\mathbf{R}_t = \mathbf{Y}_t - \widehat{\mathbf{Y}}^{\text{NP}}_t$), leaving stationary coupled anomalies.
  3. **Stage C (VAR on Residuals)**: Models cross-variable weather shocks for Days `1–3`, which naturally decay toward `0` by Days `4–7` instead of exploding.
  4. **Stage D (Reconstruction)**: $\widehat{\mathbf{Y}}^{\text{Hybrid}}_{t+h} = \widehat{\mathbf{Y}}^{\text{NP}}_{t+h} + \widehat{\mathbf{R}}^{\text{VAR}}_{t+h}$.
- **Strength**: Combines NeuralProphet's seasonal stability with VAR's coupled physics—delivering near-VAR 1-day accuracy and #1 7-day accuracy on snow depth and radiation.
- **Weakness**: If a test year's macro weather deviates from the multi-year seasonal average (e.g., an unusually cold autumn), Day `4–7` predictions drift back toward the fixed seasonal backbone.

---

## 2. Side-by-Side Architecture Summary

| Model | Univariate / Multivariate | Uses Past Lags? | 7-Day Forecast Mechanism | Interpretability |
| :--- | :---: | :---: | :--- | :--- |
| **Prophet** | Univariate | No | Pure time function $f(t)$ | High (Trend + Seasonality) |
| **NeuralProphet** | Univariate + Exog | Yes (`n_lags=7`) | Backbone + AR-Net | High (Trend + Seasonality + AR) |
| **VAR (VARX)** | Multivariate (6×6) | Yes (`p=6`) | Recursive feedback (+ Fourier exog) | Very High (Granger, IRF, FEVD) |
| **RNN (LSTM / GRU)** | Multivariate (6→6) | Yes (`14` days) | Direct parallel 7-day output | Low |
| **Seq2Seq + Attention** | Multivariate (6→6) | Yes (`14` days) | Autoregressive decoder + Attention | Medium (Attention weights) |
| **Hybrid (NP + VAR)** | Hybrid (Univariate NP + Multivariate VAR) | Yes (`p=6` on residuals) | Deterministic NP + Decaying VAR shocks | High (Backbone + Residual VAR) |

---

## 3. Verified Performance on `combined_output.csv` (Test Year `2025`)

### Average R² Across All 6 Variables

| Model | 1-Day Avg R² | 1–7 Day Mean Avg R² | Day +7 Avg R² | Best Use Case |
| :--- | :---: | :---: | :---: | :--- |
| **VAR (VARX)** | **0.7766** | *N/A (1-step / full-year)* | *N/A* | Best **1-day** forecast & causal diagnostics |
| **Hybrid (NP + VAR)** | **0.7609** | **0.6043** | **0.5564** | Best **7-day snow depth (`0.9762`) & radiation (`0.6247`, `0.7888`)** |
| **Seq2Seq + Attention** | 0.7403 | 0.5897 | 0.5542 | Best **neural 1-day** model (beats LSTM/GRU on 5/6 vars) |
| **LSTM (RNN)** | 0.7043 | 0.6066 | 0.5879 | Best neural model for **snow depth** (`0.9704` 7D R²) |
| **GRU (RNN)** | 0.6947 | **0.6121** | **0.5920** | Best **7-day temperature (`0.9147`) & humidity (`0.3549`)** |
| **Prophet (Baseline)** | 0.5146 | *0.5146 (time-only)* | *0.5146* | Simple long-horizon seasonal baseline |
