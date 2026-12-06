# Univariate Prophet Forecasting Model Evaluation

## 1. Executive Overview
- **Dataset**: `data/era5_daily.csv` (Meteorological observations at daily resolution)
- **Training Period**: `2018-01-01` to `2019-12-31` (730 observations)
- **Testing Period**: `2020-01-01` to `2020-12-31` (366 observations, Out-of-Sample)
- **Modeling Methodology**: Meta/Facebook Prophet univariate model applied **independently** to each individual feature.
- **Components Modeled**: Trend, Yearly Seasonality (Fourier order 10), Weekly Seasonality (Fourier order 3), 95% Confidence Intervals.

## 2. Test Set Performance Metrics (Out-of-Sample Year 2020)

| Feature | Test MAE | Test RMSE | Test MAPE (%) | Test R² | Train R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `2m_temperature` | 1.9547 | 2.3740 | 8.78% | 0.8861 | 0.9549 |
| `surface_solar_radiation_downwards` | 3.0591 | 3.5407 | 17.15% | 0.4227 | 0.8204 |
| `total_precipitation` | 4.2350 | 9.0206 | 52632.18% | 0.0460 | 0.2123 |
| `2m_dewpoint_temperature` | 2.5025 | 3.2405 | 21.93% | 0.7581 | 0.8548 |

## 3. Comparison with Multivariate VAR Baseline
Comparison of independent Prophet forecasts against Vector Autoregression (1-step ahead and multi-step recursive):

| Feature | Prophet RMSE | VAR 1-Step RMSE | VAR Multi-Step RMSE | Prophet R² | VAR 1-Step R² | VAR Multi-Step R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `2m_temperature` | 2.3740 | 1.0772 | 17.7590 | 0.8861 | 0.9765 | -5.3755 |
| `surface_solar_radiation_downwards` | 3.5407 | 1.6782 | 9.9423 | 0.4227 | 0.8703 | -3.5516 |
| `total_precipitation` | 9.0206 | 7.1149 | 9.6773 | 0.0460 | 0.4065 | -0.0979 |
| `2m_dewpoint_temperature` | 3.2405 | 1.4150 | 13.4171 | 0.7581 | 0.9539 | -3.1470 |

## 4. Key Findings & Diagnostic Insights
1. **Strong Yearly Seasonality Capture**: Temperature (`2m_temperature`) and dewpoint (`2m_dewpoint_temperature`) demonstrate robust periodic seasonality, allowing Prophet to capture macro seasonal oscillations smoothly over the full 366-day forecast horizon.
2. **Long-Horizon Multi-Step Superiority**: While VAR 1-step walk-forward utilizes the actual previous day's observed value, recursive multi-step VAR degrades significantly over a full year horizon (e.g. negative R²). Prophet, by leveraging parameterized Fourier yearly seasonality and smooth trend, maintains stability over 366-day recursive forecasting.
3. **Precipitation Intermittency**: Like classical linear time series models, sparse event-driven spikes in precipitation are challenging for smooth additive seasonality. Uncertainty intervals accurately widen during precipitation volatility.

## 5. Artifacts and Generated Files
- Metrics Table: [`metrics_summary.csv`](file:///D:/Avalanche research/Main/simple_prophet/output/metrics_summary.csv)
- Detailed Predictions: [`forecast_comparison.csv`](file:///D:/Avalanche research/Main/simple_prophet/output/forecast_comparison.csv)
- Plots Directory: [`plots/`](file:///D:/Avalanche research/Main/simple_prophet/output/plots)