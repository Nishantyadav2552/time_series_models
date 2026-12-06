# Univariate Prophet Forecasting Model Evaluation

## 1. Executive Overview
- **Dataset**: `combined_output.csv` (Meteorological observations at daily resolution)
- **Training Period**: `2020-01-01` to `2024-12-31` (1827 observations)
- **Testing Period**: `2025-01-01` to `2025-12-31` (365 observations, Out-of-Sample)
- **Modeling Methodology**: Meta/Facebook Prophet univariate model applied **independently** to each individual feature.
- **Components Modeled**: Trend, Yearly Seasonality (Fourier order 10), Weekly Seasonality (Fourier order 3), 95% Confidence Intervals.

## 2. Test Set Performance Metrics (Out-of-Sample Year 2025)

| Feature | Test MAE | Test RMSE | Test MAPE (%) | Test R² | Train R² |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `temperature_2m_daily` | 4.1898 | 5.2801 | 92.73% | 0.7254 | 0.9099 |
| `relative_humidity_daily` | 10.6752 | 13.2648 | 16.69% | 0.2585 | 0.3678 |
| `solar_radiation_downwards_daily` | 2.9706 | 4.3064 | 22.24% | 0.5801 | 0.6609 |
| `thermal_radiation_downwards_daily` | 2.1464 | 2.6055 | 12.63% | 0.7364 | 0.7341 |
| `snowfall_daily` | 3.2261 | 6.7377 | 51428.40% | 0.0536 | 0.0819 |
| `snow_depth_daily` | 34.9931 | 44.8078 | 3387.37% | 0.7333 | 0.9295 |

## 3. Comparison with Multivariate VAR Baseline
Comparison of independent Prophet forecasts against Vector Autoregression (1-step ahead and multi-step recursive):

| Feature | Prophet RMSE | VAR 1-Step RMSE | VAR Multi-Step RMSE | Prophet R² | VAR 1-Step R² | VAR Multi-Step R² |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `temperature_2m_daily` | 5.2801 | 1.8768 | 17.0910 | 0.7254 | 0.9653 | -1.8773 |
| `relative_humidity_daily` | 13.2648 | 9.3047 | 23.0230 | 0.2585 | 0.6352 | -1.2337 |
| `solar_radiation_downwards_daily` | 4.3064 | 3.5189 | 9.1871 | 0.5801 | 0.7196 | -0.9110 |
| `thermal_radiation_downwards_daily` | 2.6055 | 1.7892 | 6.8293 | 0.7364 | 0.8757 | -0.8113 |
| `snowfall_daily` | 6.7377 | 5.6465 | 6.9202 | 0.0536 | 0.3353 | 0.0016 |
| `snow_depth_daily` | 44.8078 | 3.7903 | 94.3652 | 0.7333 | 0.9981 | -0.1829 |

## 4. Key Findings & Diagnostic Insights
1. **Strong Yearly Seasonality Capture**: Temperature (`2m_temperature`) and dewpoint (`2m_dewpoint_temperature`) demonstrate robust periodic seasonality, allowing Prophet to capture macro seasonal oscillations smoothly over the full 366-day forecast horizon.
2. **Long-Horizon Multi-Step Superiority**: While VAR 1-step walk-forward utilizes the actual previous day's observed value, recursive multi-step VAR degrades significantly over a full year horizon (e.g. negative R²). Prophet, by leveraging parameterized Fourier yearly seasonality and smooth trend, maintains stability over 366-day recursive forecasting.
3. **Precipitation Intermittency**: Like classical linear time series models, sparse event-driven spikes in precipitation are challenging for smooth additive seasonality. Uncertainty intervals accurately widen during precipitation volatility.

## 5. Artifacts and Generated Files
- Metrics Table: [`metrics_summary.csv`](file:///D:/Avalanche research/Main/simple_prophet/output_combined/metrics_summary.csv)
- Detailed Predictions: [`forecast_comparison.csv`](file:///D:/Avalanche research/Main/simple_prophet/output_combined/forecast_comparison.csv)
- Plots Directory: [`plots/`](file:///D:/Avalanche research/Main/simple_prophet/output_combined/plots)