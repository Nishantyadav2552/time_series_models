"""
Vector Autoregression (VAR) Model for Multivariate Time Series Forecasting.
Trained strictly on 'data/era5_daily.csv'.

By default, uses 2018-2019 for training and 2020 for out-of-sample testing
(or configurable years via CLI flags). Keeps all multivariate series in the VAR system.
Outputs 1-step-ahead (walk-forward) and multi-step recursive forecasts,
complete econometric diagnostics (ADF, Durbin-Watson, Granger Causality, IRF, FEVD),
evaluation metrics (MAE, RMSE, MAPE, R2), and visualization plots.
"""

import os
import sys
import argparse
import logging
from pathlib import Path
import warnings
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.stattools import durbin_watson
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("VAR_Forecast")


logger = setup_logger()


def resolve_data_path(data_arg: str = None) -> Path:
    """Finds era5_daily.csv in the data folder."""
    if data_arg and os.path.exists(data_arg):
        return Path(data_arg).resolve()

    candidate_paths = [
        Path("data/era5_daily.csv"),
        Path("../data/era5_daily.csv"),
        Path(__file__).resolve().parent / "data" / "era5_daily.csv",
        Path(__file__).resolve().parent.parent / "data" / "era5_daily.csv",
        Path("d:/Avalanche research/Main/data/era5_daily.csv"),
    ]

    for p in candidate_paths:
        if p.exists():
            return p.resolve()

    raise FileNotFoundError(
        "Could not find 'data/era5_daily.csv'. Please ensure era5_daily.csv exists in the data directory."
    )


def load_and_preprocess_data(file_path: Path, date_col: str = None, freq: str = "D", features: list = None):
    """
    Loads era5_daily.csv, parses datetime index, enforces daily frequency,
    and checks for missing values.
    """
    logger.info(f"Loading data from: {file_path}")
    df = pd.read_csv(file_path)

    # Detect date column
    if date_col is None:
        for c in ["time", "date", "Date", "Time", "datetime", "timestamp"]:
            if c in df.columns:
                date_col = c
                break
        if date_col is None:
            date_col = df.columns[0]

    logger.info(f"Using '{date_col}' as timestamp column.")
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(by=date_col).set_index(date_col)

    if features:
        missing = [f for f in features if f not in df.columns]
        if missing:
            raise ValueError(f"Requested features not found in dataset: {missing}")
        numeric_df = df[features].select_dtypes(include=[np.number]).copy()
    else:
        numeric_df = df.select_dtypes(include=[np.number]).copy()
    if numeric_df.empty:
        raise ValueError("No numeric features found for VAR modeling.")

    # Apply daily frequency
    try:
        numeric_df = numeric_df.asfreq(freq)
    except Exception as e:
        logger.debug(f"Frequency enforcement info: {e}")

    # Interpolate any missing values linearly
    null_counts = numeric_df.isnull().sum()
    if null_counts.any():
        logger.warning(f"Found missing values:\n{null_counts[null_counts > 0]}. Imputing via interpolation.")
        numeric_df = numeric_df.interpolate(method="time").bfill().ffill()

    logger.info(f"Loaded {numeric_df.shape[0]} observations across {numeric_df.shape[1]} variables:")
    logger.info(f"Variables: {list(numeric_df.columns)}")
    logger.info(f"Date range: {numeric_df.index.min().date()} to {numeric_df.index.max().date()}")
    return numeric_df


def split_by_years_or_size(df: pd.DataFrame, train_years=None, test_years=None, test_size=None):
    """
    Splits era5_daily into training and testing partitions by calendar years.
    Defaults to all preceding years for training and the last available year for testing.
    """
    data_years = sorted(list(df.index.year.unique()))

    if train_years is None and test_years is None:
        if len(data_years) >= 2:
            test_years = [data_years[-1]]
            train_years = data_years[:-1]
        else:
            test_size = 60

    if train_years is not None and test_years is not None:
        req_train = set(train_years)
        req_test = set(test_years)
        if req_train.issubset(set(data_years)) and req_test.issubset(set(data_years)):
            logger.info(f"Splitting dataset by years -> Train={sorted(train_years)}, Test={sorted(test_years)}")
            train_df = df[df.index.year.isin(train_years)].copy()
            test_df = df[df.index.year.isin(test_years)].copy()
            return train_df, test_df

    # Fallback to test_size if specified
    n_test = 60 if test_size is None else (int(test_size) if test_size >= 1 else int(len(df) * test_size))
    logger.info(f"Splitting dataset by fixed test size: last {n_test} days.")
    train_df = df.iloc[:-n_test].copy()
    test_df = df.iloc[-n_test:].copy()
    return train_df, test_df


def adf_stationarity_check(df: pd.DataFrame, significance: float = 0.05) -> pd.DataFrame:
    """Runs ADF stationarity test on all columns."""
    results = []
    for col in df.columns:
        series = df[col].dropna()
        res = adfuller(series, autolag="AIC")
        results.append({
            "Variable": col,
            "ADF_Statistic": round(float(res[0]), 4),
            "p_value": float(res[1]),
            "Lags_Used": int(res[2]),
            "Stationary": bool(res[1] < significance),
        })
    return pd.DataFrame(results)


def build_fourier_exog(index: pd.DatetimeIndex, n_harmonics: int = 2, origin: pd.Timestamp = None) -> pd.DataFrame:
    """Builds yearly Fourier seasonal exogenous regressors (sin/cos pairs) for VARX."""
    if n_harmonics <= 0:
        return None
    ref = origin if origin is not None else index.min()
    t_days = (index - ref).total_seconds() / 86400.0
    exog_data = {}
    for k in range(1, n_harmonics + 1):
        angle = 2.0 * np.pi * k * t_days / 365.25
        exog_data[f"fourier_sin_{k}"] = np.sin(angle)
        exog_data[f"fourier_cos_{k}"] = np.cos(angle)
    return pd.DataFrame(exog_data, index=index)


def clip_physical_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """Clamps forecasted meteorological variables to physically valid bounds."""
    out = df.copy()
    for col in out.columns:
        low_col = col.lower()
        if "relative_humidity" in low_col:
            out[col] = out[col].clip(0.0, 100.0)
        elif any(k in low_col for k in ("snowfall", "snow_depth", "total_precipitation", "solar_radiation")):
            out[col] = out[col].clip(lower=0.0)
    return out


def compute_metrics(actual: pd.Series, predicted: pd.Series) -> dict:
    """Calculates MAE, RMSE, MAPE, and R2 regression error metrics."""
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))

    denom = np.abs(actual)
    mask = denom > 1e-5
    if np.sum(mask) > 0:
        mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / denom[mask])) * 100)
    else:
        mape = np.nan

    r2 = r2_score(actual, predicted)
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "R2": r2}


def run_var_experiment(
    df: pd.DataFrame,
    train_years=None,
    test_years=None,
    test_size: int = None,
    auto_diff: bool = False,
    force_diff: bool = False,
    selected_lag: int = None,
    ic_criterion: str = "aic",
    maxlags: int = 14,
    fourier_harmonics: int = 2,
    clip_bounds: bool = True,
    output_dir: Path = Path("VAR/output"),
    save_plots: bool = True,
    short_horizon: int = 7,
    medium_horizon: int = 30,
):
    """
    Fits VAR multivariate system on training set, evaluates diagnostics,
    generates 1-step walk-forward and recursive multi-step forecasts on test set,
    and produces evaluation reports and plots.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    # 1. Train / Test Split
    train_orig, test_orig = split_by_years_or_size(
        df, train_years=train_years, test_years=test_years, test_size=test_size
    )
    cols = list(train_orig.columns)
    n_test = len(test_orig)
    logger.info(f"Split sizes -> Train: {train_orig.shape[0]} rows, Test: {test_orig.shape[0]} rows.")

    # 2. Stationarity Assessment
    adf_train_raw = adf_stationarity_check(train_orig)
    logger.info("\n--- Augmented Dickey-Fuller Test on Raw Training Series ---")
    print(adf_train_raw.to_string(index=False))

    all_stationary = adf_train_raw["Stationary"].all()
    should_difference = force_diff or (auto_diff and not all_stationary)

    diff_order = 0
    if should_difference:
        diff_order = 1
        logger.info("\nApplying first difference (d=1) to achieve stationarity.")
        train_var = train_orig.diff().dropna()
        adf_train_diff = adf_stationarity_check(train_var)
        logger.info("\n--- Augmented Dickey-Fuller Test after 1st Difference ---")
        print(adf_train_diff.to_string(index=False))
    else:
        logger.info("Series is stationary or differencing was bypassed.")
        train_var = train_orig.copy()

    # 3. Lag Order Selection (with optional Fourier yearly seasonal exog)
    fourier_origin = train_orig.index.min()
    exog_train = build_fourier_exog(train_var.index, n_harmonics=fourier_harmonics, origin=fourier_origin)
    exog_test = build_fourier_exog(test_orig.index, n_harmonics=fourier_harmonics, origin=fourier_origin)
    if exog_train is not None:
        logger.info(f"Using {fourier_harmonics} yearly Fourier seasonal harmonic(s) ({exog_train.shape[1]} exog regressors).")

    model = VAR(train_var, exog=exog_train)
    maxlags = min(maxlags, max(2, int((len(train_var) - 1) / (train_var.shape[1] * 3))))
    logger.info(f"\nEvaluating lag orders up to maxlags={maxlags}...")
    order_selector = model.select_order(maxlags=maxlags)
    logger.info("\n" + str(order_selector.summary()))

    # Save order selection table
    pd.DataFrame({
        "Criterion": ["AIC", "BIC", "HQIC", "FPE"],
        "Optimal_Lag": [
            order_selector.aic,
            order_selector.bic,
            order_selector.hqic,
            order_selector.fpe,
        ],
    }).to_csv(output_dir / "order_selection.csv", index=False)

    if selected_lag is not None and selected_lag > 0:
        lag = selected_lag
        logger.info(f"Using user-specified lag order: p={lag}")
    else:
        criterion_map = {
            "bic": order_selector.bic,
            "aic": order_selector.aic,
            "hqic": order_selector.hqic,
            "fpe": order_selector.fpe,
        }
        lag = criterion_map.get(ic_criterion.lower(), order_selector.bic)
        if lag == 0:
            logger.warning("Selected lag 0; setting lag order to 1.")
            lag = 1
        logger.info(f"Selected optimal lag order via {ic_criterion.upper()}: p={lag}")

    # 4. Model Estimation
    logger.info(f"\nFitting VAR(p={lag}) with {len(cols)} equations on training set...")
    var_results = model.fit(lag)
    logger.info("VAR model estimated successfully.")

    # Save summary
    with open(output_dir / "model_summary.txt", "w", encoding="utf-8") as f:
        f.write(str(var_results.summary()))

    # 5. Model Diagnostics: Durbin-Watson statistic
    dw_stats = durbin_watson(var_results.resid)
    dw_df = pd.DataFrame({
        "Variable": train_var.columns,
        "Durbin_Watson": [round(val, 4) for val in dw_stats],
        "Interpretation": [
            "No autocorrelation (~2.0)" if 1.7 <= val <= 2.3 else "Autocorrelation check"
            for val in dw_stats
        ],
    })
    logger.info("\n--- Durbin-Watson Residual Autocorrelation Test ---")
    print(dw_df.to_string(index=False))
    dw_df.to_csv(output_dir / "durbin_watson_stats.csv", index=False)

    # 6. Granger Causality Matrix
    logger.info("\nComputing Pairwise Granger Causality Tests across all variables...")
    granger_records = []
    gc_pvalues_matrix = pd.DataFrame(index=cols, columns=cols, dtype=float)

    for causing_col in cols:
        for caused_col in cols:
            if causing_col == caused_col:
                gc_pvalues_matrix.loc[caused_col, causing_col] = np.nan
                continue
            try:
                gc_test = var_results.test_causality(caused_col, causing_col, kind="f")
                stat = float(gc_test.test_statistic)
                pval = float(gc_test.pvalue)
                gc_pvalues_matrix.loc[caused_col, causing_col] = pval
                granger_records.append({
                    "Causing_Variable": causing_col,
                    "Caused_Variable": caused_col,
                    "F_Statistic": round(stat, 4),
                    "p_value": pval,
                    "Significant_at_5%": bool(pval < 0.05),
                })
            except Exception as e:
                logger.debug(f"Granger causality skip for {causing_col} -> {caused_col}: {e}")

    pd.DataFrame(granger_records).to_csv(output_dir / "granger_causality.csv", index=False)

    # 7. Out-of-Sample Forecasting
    logger.info(f"\nForecasting {n_test} test steps...")
    lag_order = var_results.k_ar

    # A) Multi-Step Recursive Forecast
    forecast_input = train_var.values[-lag_order:]
    exog_future_multi = exog_test.values if exog_test is not None else None
    fc_diff_vals, lower_vals, upper_vals = var_results.forecast_interval(
        y=forecast_input, steps=n_test, alpha=0.05, exog_future=exog_future_multi
    )
    fc_diff_df = pd.DataFrame(fc_diff_vals, index=test_orig.index, columns=cols)
    lower_diff_df = pd.DataFrame(lower_vals, index=test_orig.index, columns=cols)
    upper_diff_df = pd.DataFrame(upper_vals, index=test_orig.index, columns=cols)

    if diff_order == 1:
        last_train_levels = train_orig.iloc[-1]
        fc_multistep = fc_diff_df.cumsum() + last_train_levels
        lower_multistep = lower_diff_df.cumsum() + last_train_levels
        upper_multistep = upper_diff_df.cumsum() + last_train_levels
    else:
        fc_multistep = fc_diff_df
        lower_multistep = lower_diff_df
        upper_multistep = upper_diff_df

    # B) 1-Step-Ahead Walk-Forward Forecast
    logger.info("Computing 1-Step-Ahead Walk-Forward Forecasts...")
    walk_forward_preds = []
    for i in range(n_test):
        if i == 0:
            current_input = train_var.values[-lag_order:]
            prev_level = train_orig.iloc[-1]
        else:
            if diff_order == 1:
                history_diff = pd.concat([train_var, test_orig.iloc[:i].diff().dropna()])
                current_input = history_diff.values[-lag_order:]
                prev_level = test_orig.iloc[i - 1]
            else:
                history_levels = pd.concat([train_orig, test_orig.iloc[:i]])
                current_input = history_levels.values[-lag_order:]
                prev_level = None

        exog_step = exog_test.iloc[i:i + 1].values if exog_test is not None else None
        step_pred = var_results.forecast(current_input, steps=1, exog_future=exog_step)[0]
        if diff_order == 1:
            pred_level = prev_level + step_pred
        else:
            pred_level = step_pred
        walk_forward_preds.append(pred_level)

    fc_1step = pd.DataFrame(walk_forward_preds, index=test_orig.index, columns=cols)

    if clip_bounds:
        fc_1step = clip_physical_bounds(fc_1step)
        fc_multistep = clip_physical_bounds(fc_multistep)
        lower_multistep = clip_physical_bounds(lower_multistep)
        upper_multistep = clip_physical_bounds(upper_multistep)

    # 8. Evaluation Metrics
    metrics_summary = []
    comp_records = []

    n_short = min(short_horizon, n_test)
    n_med = min(medium_horizon, n_test)

    for c in cols:
        actual = test_orig[c]
        m_multi = compute_metrics(actual, fc_multistep[c])
        m_1step = compute_metrics(actual, fc_1step[c])
        m_short = compute_metrics(actual.iloc[:n_short], fc_multistep[c].iloc[:n_short])
        m_med = compute_metrics(actual.iloc[:n_med], fc_multistep[c].iloc[:n_med])
        m_1step_short = compute_metrics(actual.iloc[:n_short], fc_1step[c].iloc[:n_short])
        m_1step_med = compute_metrics(actual.iloc[:n_med], fc_1step[c].iloc[:n_med])

        metrics_summary.append({
            "Variable": c,
            "1Step_MAE": m_1step["MAE"],
            "1Step_RMSE": m_1step["RMSE"],
            "1Step_MAPE(%)": m_1step["MAPE(%)"],
            "1Step_R2": m_1step["R2"],
            f"1Step_{n_short}D_MAE": m_1step_short["MAE"],
            f"1Step_{n_short}D_RMSE": m_1step_short["RMSE"],
            f"1Step_{n_short}D_MAPE(%)": m_1step_short["MAPE(%)"],
            f"1Step_{n_short}D_R2": m_1step_short["R2"],
            f"1Step_{n_med}D_MAE": m_1step_med["MAE"],
            f"1Step_{n_med}D_RMSE": m_1step_med["RMSE"],
            f"1Step_{n_med}D_MAPE(%)": m_1step_med["MAPE(%)"],
            f"1Step_{n_med}D_R2": m_1step_med["R2"],
            f"MultiStep_{n_short}D_MAE": m_short["MAE"],
            f"MultiStep_{n_short}D_RMSE": m_short["RMSE"],
            f"MultiStep_{n_short}D_MAPE(%)": m_short["MAPE(%)"],
            f"MultiStep_{n_short}D_R2": m_short["R2"],
            f"MultiStep_{n_med}D_MAE": m_med["MAE"],
            f"MultiStep_{n_med}D_RMSE": m_med["RMSE"],
            f"MultiStep_{n_med}D_MAPE(%)": m_med["MAPE(%)"],
            f"MultiStep_{n_med}D_R2": m_med["R2"],
            "MultiStep_MAE": m_multi["MAE"],
            "MultiStep_RMSE": m_multi["RMSE"],
            "MultiStep_MAPE(%)": m_multi["MAPE(%)"],
            "MultiStep_R2": m_multi["R2"],
            "MultiStep_Full_MAE": m_multi["MAE"],
            "MultiStep_Full_RMSE": m_multi["RMSE"],
            "MultiStep_Full_MAPE(%)": m_multi["MAPE(%)"],
            "MultiStep_Full_R2": m_multi["R2"],
        })

        for date, act, f1, fm, lo, up in zip(
            test_orig.index,
            actual,
            fc_1step[c],
            fc_multistep[c],
            lower_multistep[c],
            upper_multistep[c],
        ):
            comp_records.append({
                "Date": date,
                "Variable": c,
                "Actual": act,
                "Forecast_1Step": f1,
                "Forecast_MultiStep": fm,
                "Lower_95_MultiStep": lo,
                "Upper_95_MultiStep": up,
            })

    metrics_df = pd.DataFrame(metrics_summary)
    metrics_df.to_csv(output_dir / "metrics_summary.csv", index=False)

    comp_df = pd.DataFrame(comp_records)
    comp_df.to_csv(output_dir / "forecast_comparison.csv", index=False)

    # Save dedicated short (7-day) and medium (30-day) forecast subsets
    short_dates = set(test_orig.index[:n_short])
    med_dates = set(test_orig.index[:n_med])
    comp_df[comp_df["Date"].isin(short_dates)].to_csv(output_dir / f"forecast_multistep_{n_short}day.csv", index=False)
    comp_df[comp_df["Date"].isin(med_dates)].to_csv(output_dir / f"forecast_multistep_{n_med}day.csv", index=False)
    comp_df[comp_df["Date"].isin(short_dates)][["Date", "Variable", "Actual", "Forecast_1Step"]].to_csv(
        output_dir / f"forecast_1step_{n_short}day.csv", index=False
    )
    comp_df[comp_df["Date"].isin(med_dates)][["Date", "Variable", "Actual", "Forecast_1Step"]].to_csv(
        output_dir / f"forecast_1step_{n_med}day.csv", index=False
    )

    logger.info("\n================ FORECAST EVALUATION METRICS (TEST SET) ================")
    summary_cols_display = [
        "Variable",
        f"1Step_{n_short}D_MAE", f"1Step_{n_short}D_R2",
        f"1Step_{n_med}D_MAE", f"1Step_{n_med}D_R2",
        f"MultiStep_{n_short}D_MAE", f"MultiStep_{n_short}D_R2",
        f"MultiStep_{n_med}D_MAE", f"MultiStep_{n_med}D_R2",
        "1Step_MAE", "1Step_R2",
        "MultiStep_Full_MAE", "MultiStep_Full_R2",
    ]
    print(metrics_df[summary_cols_display].to_string(index=False))

    # 9. Visualization
    if save_plots:
        logger.info("\nGenerating and saving visualization plots...")
        n_cols = len(cols)
        n_rows = int(np.ceil(n_cols / 2))
        test_yr = str(test_orig.index.year.min()) if test_orig.index.year.min() == test_orig.index.year.max() else f"{test_orig.index.year.min()}-{test_orig.index.year.max()}"
        train_end_yr = str(train_orig.index.year.max())
        test_start_str = test_orig.index[0].strftime("%Y-%m-%d")

        # Helper for safe saving to prevent Windows file locking issues
        def safe_savefig(figure, file_path, dpi=200):
            try:
                figure.savefig(file_path, dpi=dpi)
            except Exception as err:
                logger.warning(f"Initial save failed for {file_path.name}: {err}. Retrying with overwrite...")
                try:
                    if file_path.exists():
                        file_path.unlink()
                    figure.savefig(file_path, dpi=dpi)
                except Exception as err2:
                    logger.error(f"Could not save {file_path.name}: {err2}")
            plt.close(figure)

        # Plot 1: 1-Step-Ahead Walk-Forward Forecast vs Actual
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows))
        axes = axes.flatten()

        for idx, c in enumerate(cols):
            ax = axes[idx]
            ax.plot(test_orig.index, test_orig[c], label=f"Actual Test ({test_yr})", color="#1f77b4", linewidth=1.8)
            ax.plot(fc_1step.index, fc_1step[c], label="1-Step Forecast (Re-anchored)", color="#d62728", linestyle="--", linewidth=1.5)
            r2_val = metrics_df.loc[metrics_df["Variable"] == c, "1Step_R2"].values[0]
            mae_val = metrics_df.loc[metrics_df["Variable"] == c, "1Step_MAE"].values[0]
            rmse_val = metrics_df.loc[metrics_df["Variable"] == c, "1Step_RMSE"].values[0]
            ax.set_title(f"{c} [1-Step: R² = {r2_val:.3f} | MAE = {mae_val:.2f} | RMSE = {rmse_val:.2f}]", fontsize=11, fontweight="bold")
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel(c, fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8)

        for idx in range(n_cols, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plot_1step_path = plots_dir / "forecast_1step_vs_actual.png"
        safe_savefig(fig, plot_1step_path)
        logger.info(f"Saved 1-step forecast plot to: {plot_1step_path}")

        # Plot 1b: 7-Day & 30-Day 1-Step Prediction Side-by-Side Comparison
        fig, axes = plt.subplots(n_cols, 2, figsize=(18, 3.8 * n_cols))
        if n_cols == 1:
            axes = np.array([axes])

        for idx, c in enumerate(cols):
            # Left Subplot: 7-Day 1-Step Forecast
            ax_7 = axes[idx, 0]
            ax_7.plot(
                test_orig.index[:n_short],
                test_orig[c].iloc[:n_short],
                label="Actual Observed",
                color="#1f77b4",
                marker="o",
                markersize=5,
                linewidth=1.8,
            )
            ax_7.plot(
                fc_1step.index[:n_short],
                fc_1step[c].iloc[:n_short],
                label=f"VAR {n_short}-Day 1-Step",
                color="#d62728",
                marker="s",
                markersize=4.5,
                linestyle="--",
                linewidth=1.8,
            )
            r2_1_7 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_short}D_R2"].values[0]
            mae_1_7 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_short}D_MAE"].values[0]
            rmse_1_7 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_short}D_RMSE"].values[0]
            ax_7.set_title(
                f"{c} [{n_short}-Day 1-Step: R² = {r2_1_7:.3f} | MAE = {mae_1_7:.2f} | RMSE = {rmse_1_7:.2f}]",
                fontsize=10.5,
                fontweight="bold",
            )
            ax_7.set_xlabel("Date", fontsize=9)
            ax_7.set_ylabel(c, fontsize=9)
            ax_7.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax_7.xaxis.set_major_locator(mdates.DayLocator())
            plt.setp(ax_7.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
            ax_7.grid(True, linestyle="--", alpha=0.5)
            ax_7.legend(loc="upper left", fontsize=8)

            # Right Subplot: 30-Day 1-Step Forecast
            ax_30 = axes[idx, 1]
            ax_30.plot(
                test_orig.index[:n_med],
                test_orig[c].iloc[:n_med],
                label="Actual Observed",
                color="#1f77b4",
                linewidth=1.8,
            )
            ax_30.plot(
                fc_1step.index[:n_med],
                fc_1step[c].iloc[:n_med],
                label=f"VAR {n_med}-Day 1-Step",
                color="#d62728",
                linestyle="--",
                linewidth=1.8,
            )
            # Demarcate 7-day boundary inside 30-day view
            ax_30.axvline(
                test_orig.index[n_short - 1],
                color="#333333",
                linestyle=":",
                linewidth=1.5,
                alpha=0.8,
                label=f"{n_short}-Day Boundary",
            )
            ax_30.axvspan(
                test_orig.index[0],
                test_orig.index[n_short - 1],
                color="#d62728",
                alpha=0.06,
                label=f"First {n_short} Days",
            )
            r2_1_30 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_med}D_R2"].values[0]
            mae_1_30 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_med}D_MAE"].values[0]
            rmse_1_30 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_med}D_RMSE"].values[0]
            ax_30.set_title(
                f"{c} [{n_med}-Day 1-Step: R² = {r2_1_30:.3f} | MAE = {mae_1_30:.2f} | RMSE = {rmse_1_30:.2f}]",
                fontsize=10.5,
                fontweight="bold",
            )
            ax_30.set_xlabel("Date", fontsize=9)
            ax_30.set_ylabel(c, fontsize=9)
            ax_30.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax_30.xaxis.set_major_locator(mdates.DayLocator(interval=5))
            plt.setp(ax_30.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
            ax_30.grid(True, linestyle="--", alpha=0.5)
            ax_30.legend(loc="upper left", fontsize=8)

        fig.suptitle(
            f"Vector Autoregression (VAR): {n_short}-Day vs {n_med}-Day 1-Step-Ahead Walk-Forward Forecasts",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )
        plt.tight_layout()
        plot_1step_7d_30d_path = plots_dir / "forecast_1step_7d_and_30d.png"
        safe_savefig(fig, plot_1step_7d_30d_path)
        logger.info(f"Saved 7-day and 30-day 1-step comparison plot to: {plot_1step_7d_30d_path}")

        # Plot 1c: Dedicated 7-Day 1-Step Forecast Plot (2x2 Grid)
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows))
        axes = axes.flatten()
        for idx, c in enumerate(cols):
            ax = axes[idx]
            ax.plot(
                test_orig.index[:n_short],
                test_orig[c].iloc[:n_short],
                label=f"Actual Observed ({n_short} Days)",
                color="#1f77b4",
                marker="o",
                markersize=6,
                linewidth=2.0,
            )
            ax.plot(
                fc_1step.index[:n_short],
                fc_1step[c].iloc[:n_short],
                label=f"{n_short}-Day VAR 1-Step",
                color="#d62728",
                marker="s",
                markersize=5,
                linestyle="--",
                linewidth=1.8,
            )
            r2_1_7 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_short}D_R2"].values[0]
            mae_1_7 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_short}D_MAE"].values[0]
            rmse_1_7 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_short}D_RMSE"].values[0]
            ax.set_title(f"{c} [{n_short}-Day 1-Step: R² = {r2_1_7:.3f} | MAE = {mae_1_7:.2f} | RMSE = {rmse_1_7:.2f}]", fontsize=11, fontweight="bold")
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel(c, fontsize=9)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax.xaxis.set_major_locator(mdates.DayLocator())
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8)

        for idx in range(n_cols, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plot_1step_7d_path = plots_dir / "forecast_1step_7day.png"
        safe_savefig(fig, plot_1step_7d_path)
        logger.info(f"Saved 7-day 1-step forecast plot to: {plot_1step_7d_path}")

        # Plot 1d: Dedicated 30-Day 1-Step Forecast Plot (2x2 Grid)
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows))
        axes = axes.flatten()
        for idx, c in enumerate(cols):
            ax = axes[idx]
            ax.plot(
                test_orig.index[:n_med],
                test_orig[c].iloc[:n_med],
                label=f"Actual Observed ({n_med} Days)",
                color="#1f77b4",
                linewidth=1.8,
            )
            ax.plot(
                fc_1step.index[:n_med],
                fc_1step[c].iloc[:n_med],
                label=f"{n_med}-Day VAR 1-Step",
                color="#d62728",
                linestyle="--",
                linewidth=1.8,
            )
            ax.axvline(
                test_orig.index[n_short - 1],
                color="#333333",
                linestyle=":",
                linewidth=1.5,
                alpha=0.8,
                label=f"{n_short}-Day Horizon Boundary",
            )
            r2_1_30 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_med}D_R2"].values[0]
            mae_1_30 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_med}D_MAE"].values[0]
            rmse_1_30 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_med}D_RMSE"].values[0]
            ax.set_title(f"{c} [{n_med}-Day 1-Step: R² = {r2_1_30:.3f} | MAE = {mae_1_30:.2f} | RMSE = {rmse_1_30:.2f}]", fontsize=11, fontweight="bold")
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel(c, fontsize=9)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8)

        for idx in range(n_cols, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plot_1step_30d_path = plots_dir / "forecast_1step_30day.png"
        safe_savefig(fig, plot_1step_30d_path)
        logger.info(f"Saved 30-day 1-step forecast plot to: {plot_1step_30d_path}")

        # Plot 2: Multi-Step Recursive Forecast vs Actual (Matching Layout and Styling)
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows))
        axes = axes.flatten()

        for idx, c in enumerate(cols):
            ax = axes[idx]
            ax.plot(test_orig.index, test_orig[c], label=f"Actual Test ({test_yr})", color="#1f77b4", linewidth=1.8)
            ax.plot(fc_multistep.index, fc_multistep[c], label="Multi-Step Forecast (Autonomous)", color="#ff7f0e", linestyle="--", linewidth=1.6)
            ax.fill_between(
                fc_multistep.index,
                lower_multistep[c],
                upper_multistep[c],
                color="#ff7f0e",
                alpha=0.18,
                label="95% Confidence Interval",
            )
            r2_val = metrics_df.loc[metrics_df["Variable"] == c, "MultiStep_R2"].values[0]
            mae_val = metrics_df.loc[metrics_df["Variable"] == c, "MultiStep_MAE"].values[0]
            rmse_val = metrics_df.loc[metrics_df["Variable"] == c, "MultiStep_RMSE"].values[0]
            ax.set_title(f"{c} [Multi-Step: R² = {r2_val:.3f} | MAE = {mae_val:.2f} | RMSE = {rmse_val:.2f}]", fontsize=11, fontweight="bold")
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel(c, fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8)

        for idx in range(n_cols, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plot_multi_path = plots_dir / "forecast_multistep_vs_actual.png"
        safe_savefig(fig, plot_multi_path)
        logger.info(f"Saved multi-step forecast plot to: {plot_multi_path}")

        # Plot 2b: 7-Day & 30-Day Multi-Step Prediction Side-by-Side Comparison
        fig, axes = plt.subplots(n_cols, 2, figsize=(18, 3.8 * n_cols))
        if n_cols == 1:
            axes = np.array([axes])

        for idx, c in enumerate(cols):
            # Left Subplot: 7-Day Multi-Step Forecast
            ax_7 = axes[idx, 0]
            ax_7.plot(
                test_orig.index[:n_short],
                test_orig[c].iloc[:n_short],
                label="Actual Observed",
                color="#1f77b4",
                marker="o",
                markersize=5,
                linewidth=1.8,
            )
            ax_7.plot(
                fc_multistep.index[:n_short],
                fc_multistep[c].iloc[:n_short],
                label=f"VAR {n_short}-Day Multi-Step",
                color="#d62728",
                marker="s",
                markersize=4.5,
                linestyle="--",
                linewidth=1.8,
            )
            ax_7.fill_between(
                fc_multistep.index[:n_short],
                lower_multistep[c].iloc[:n_short],
                upper_multistep[c].iloc[:n_short],
                color="#d62728",
                alpha=0.18,
                label="95% CI",
            )
            r2_7 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_short}D_R2"].values[0]
            mae_7 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_short}D_MAE"].values[0]
            rmse_7 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_short}D_RMSE"].values[0]
            ax_7.set_title(
                f"{c} [{n_short}-Day Multi-Step: R² = {r2_7:.3f} | MAE = {mae_7:.2f} | RMSE = {rmse_7:.2f}]",
                fontsize=10.5,
                fontweight="bold",
            )
            ax_7.set_xlabel("Date", fontsize=9)
            ax_7.set_ylabel(c, fontsize=9)
            ax_7.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax_7.xaxis.set_major_locator(mdates.DayLocator())
            plt.setp(ax_7.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
            ax_7.grid(True, linestyle="--", alpha=0.5)
            ax_7.legend(loc="upper left", fontsize=8)

            # Right Subplot: 30-Day Multi-Step Forecast
            ax_30 = axes[idx, 1]
            ax_30.plot(
                test_orig.index[:n_med],
                test_orig[c].iloc[:n_med],
                label="Actual Observed",
                color="#1f77b4",
                linewidth=1.8,
            )
            ax_30.plot(
                fc_multistep.index[:n_med],
                fc_multistep[c].iloc[:n_med],
                label=f"VAR {n_med}-Day Multi-Step",
                color="#ff7f0e",
                linestyle="--",
                linewidth=1.8,
            )
            ax_30.fill_between(
                fc_multistep.index[:n_med],
                lower_multistep[c].iloc[:n_med],
                upper_multistep[c].iloc[:n_med],
                color="#ff7f0e",
                alpha=0.18,
                label="95% CI",
            )
            # Demarcate 7-day boundary inside 30-day view
            ax_30.axvline(
                test_orig.index[n_short - 1],
                color="#333333",
                linestyle=":",
                linewidth=1.5,
                alpha=0.8,
                label=f"{n_short}-Day Boundary",
            )
            ax_30.axvspan(
                test_orig.index[0],
                test_orig.index[n_short - 1],
                color="#d62728",
                alpha=0.06,
                label=f"First {n_short} Days",
            )
            r2_30 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_med}D_R2"].values[0]
            mae_30 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_med}D_MAE"].values[0]
            rmse_30 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_med}D_RMSE"].values[0]
            ax_30.set_title(
                f"{c} [{n_med}-Day Multi-Step: R² = {r2_30:.3f} | MAE = {mae_30:.2f} | RMSE = {rmse_30:.2f}]",
                fontsize=10.5,
                fontweight="bold",
            )
            ax_30.set_xlabel("Date", fontsize=9)
            ax_30.set_ylabel(c, fontsize=9)
            ax_30.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax_30.xaxis.set_major_locator(mdates.DayLocator(interval=5))
            plt.setp(ax_30.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
            ax_30.grid(True, linestyle="--", alpha=0.5)
            ax_30.legend(loc="upper left", fontsize=8)

        fig.suptitle(
            f"Vector Autoregression (VAR): {n_short}-Day vs {n_med}-Day Multi-Step Forecasts",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )
        plt.tight_layout()
        plot_7d_30d_path = plots_dir / "forecast_multistep_7d_and_30d.png"
        safe_savefig(fig, plot_7d_30d_path)
        logger.info(f"Saved 7-day and 30-day multi-step comparison plot to: {plot_7d_30d_path}")

        # Plot 2c: Dedicated 7-Day Multi-Step Forecast Plot (2x2 Grid)
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows))
        axes = axes.flatten()
        for idx, c in enumerate(cols):
            ax = axes[idx]
            ax.plot(
                test_orig.index[:n_short],
                test_orig[c].iloc[:n_short],
                label=f"Actual Observed ({n_short} Days)",
                color="#1f77b4",
                marker="o",
                markersize=6,
                linewidth=2.0,
            )
            ax.plot(
                fc_multistep.index[:n_short],
                fc_multistep[c].iloc[:n_short],
                label=f"{n_short}-Day VAR Multi-Step",
                color="#d62728",
                marker="s",
                markersize=5,
                linestyle="--",
                linewidth=1.8,
            )
            ax.fill_between(
                fc_multistep.index[:n_short],
                lower_multistep[c].iloc[:n_short],
                upper_multistep[c].iloc[:n_short],
                color="#d62728",
                alpha=0.18,
                label="95% Confidence Interval",
            )
            r2_7 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_short}D_R2"].values[0]
            mae_7 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_short}D_MAE"].values[0]
            rmse_7 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_short}D_RMSE"].values[0]
            ax.set_title(f"{c} [{n_short}-Day: R² = {r2_7:.3f} | MAE = {mae_7:.2f} | RMSE = {rmse_7:.2f}]", fontsize=11, fontweight="bold")
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel(c, fontsize=9)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax.xaxis.set_major_locator(mdates.DayLocator())
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8)

        for idx in range(n_cols, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plot_7d_path = plots_dir / "forecast_multistep_7day.png"
        safe_savefig(fig, plot_7d_path)
        logger.info(f"Saved 7-day multi-step forecast plot to: {plot_7d_path}")

        # Plot 2d: Dedicated 30-Day Multi-Step Forecast Plot (2x2 Grid)
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows))
        axes = axes.flatten()
        for idx, c in enumerate(cols):
            ax = axes[idx]
            ax.plot(
                test_orig.index[:n_med],
                test_orig[c].iloc[:n_med],
                label=f"Actual Observed ({n_med} Days)",
                color="#1f77b4",
                linewidth=1.8,
            )
            ax.plot(
                fc_multistep.index[:n_med],
                fc_multistep[c].iloc[:n_med],
                label=f"{n_med}-Day VAR Multi-Step",
                color="#ff7f0e",
                linestyle="--",
                linewidth=1.8,
            )
            ax.fill_between(
                fc_multistep.index[:n_med],
                lower_multistep[c].iloc[:n_med],
                upper_multistep[c].iloc[:n_med],
                color="#ff7f0e",
                alpha=0.18,
                label="95% Confidence Interval",
            )
            ax.axvline(
                test_orig.index[n_short - 1],
                color="#333333",
                linestyle=":",
                linewidth=1.5,
                alpha=0.8,
                label=f"{n_short}-Day Horizon Boundary",
            )
            r2_30 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_med}D_R2"].values[0]
            mae_30 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_med}D_MAE"].values[0]
            rmse_30 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_med}D_RMSE"].values[0]
            ax.set_title(f"{c} [{n_med}-Day: R² = {r2_30:.3f} | MAE = {mae_30:.2f} | RMSE = {rmse_30:.2f}]", fontsize=11, fontweight="bold")
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel(c, fontsize=9)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=5))
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8)

        for idx in range(n_cols, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plot_30d_path = plots_dir / "forecast_multistep_30day.png"
        safe_savefig(fig, plot_30d_path)
        logger.info(f"Saved 30-day multi-step forecast plot to: {plot_30d_path}")

        # Plot 2e: 7-Day & 30-Day Comparison Overlay (Actual vs 1-Step vs Multi-Step)
        fig, axes = plt.subplots(n_cols, 2, figsize=(18, 4.0 * n_cols))
        if n_cols == 1:
            axes = np.array([axes])

        for idx, c in enumerate(cols):
            # Left: 7-Day Overlay
            ax_7 = axes[idx, 0]
            ax_7.plot(
                test_orig.index[:n_short],
                test_orig[c].iloc[:n_short],
                label="Actual Observed",
                color="#1f77b4",
                marker="o",
                markersize=5,
                linewidth=1.8,
            )
            ax_7.plot(
                fc_1step.index[:n_short],
                fc_1step[c].iloc[:n_short],
                label="1-Step Walk-Forward",
                color="#2ca02c",
                linestyle="--",
                marker="^",
                markersize=4.5,
                linewidth=1.6,
            )
            ax_7.plot(
                fc_multistep.index[:n_short],
                fc_multistep[c].iloc[:n_short],
                label="Multi-Step Recursive",
                color="#d62728",
                linestyle="-.",
                marker="s",
                markersize=4.5,
                linewidth=1.6,
            )
            ax_7.fill_between(
                fc_multistep.index[:n_short],
                lower_multistep[c].iloc[:n_short],
                upper_multistep[c].iloc[:n_short],
                color="#d62728",
                alpha=0.15,
                label="Multi-Step 95% CI",
            )
            r2_1_7 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_short}D_R2"].values[0]
            r2_m_7 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_short}D_R2"].values[0]
            ax_7.set_title(
                f"{c} [{n_short}-Day Comparison: 1-Step R² = {r2_1_7:.3f} vs Multi-Step R² = {r2_m_7:.3f}]",
                fontsize=10.5,
                fontweight="bold",
            )
            ax_7.set_xlabel("Date", fontsize=9)
            ax_7.set_ylabel(c, fontsize=9)
            ax_7.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax_7.xaxis.set_major_locator(mdates.DayLocator())
            plt.setp(ax_7.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
            ax_7.grid(True, linestyle="--", alpha=0.5)
            ax_7.legend(loc="upper left", fontsize=8)

            # Right: 30-Day Overlay
            ax_30 = axes[idx, 1]
            ax_30.plot(
                test_orig.index[:n_med],
                test_orig[c].iloc[:n_med],
                label="Actual Observed",
                color="#1f77b4",
                linewidth=1.8,
            )
            ax_30.plot(
                fc_1step.index[:n_med],
                fc_1step[c].iloc[:n_med],
                label="1-Step Walk-Forward",
                color="#2ca02c",
                linestyle="--",
                linewidth=1.6,
            )
            ax_30.plot(
                fc_multistep.index[:n_med],
                fc_multistep[c].iloc[:n_med],
                label="Multi-Step Recursive",
                color="#ff7f0e",
                linestyle="-.",
                linewidth=1.6,
            )
            ax_30.fill_between(
                fc_multistep.index[:n_med],
                lower_multistep[c].iloc[:n_med],
                upper_multistep[c].iloc[:n_med],
                color="#ff7f0e",
                alpha=0.15,
                label="Multi-Step 95% CI",
            )
            ax_30.axvline(
                test_orig.index[n_short - 1],
                color="#333333",
                linestyle=":",
                linewidth=1.5,
                alpha=0.8,
                label=f"{n_short}-Day Boundary",
            )
            r2_1_30 = metrics_df.loc[metrics_df["Variable"] == c, f"1Step_{n_med}D_R2"].values[0]
            r2_m_30 = metrics_df.loc[metrics_df["Variable"] == c, f"MultiStep_{n_med}D_R2"].values[0]
            ax_30.set_title(
                f"{c} [{n_med}-Day Comparison: 1-Step R² = {r2_1_30:.3f} vs Multi-Step R² = {r2_m_30:.3f}]",
                fontsize=10.5,
                fontweight="bold",
            )
            ax_30.set_xlabel("Date", fontsize=9)
            ax_30.set_ylabel(c, fontsize=9)
            ax_30.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
            ax_30.xaxis.set_major_locator(mdates.DayLocator(interval=5))
            plt.setp(ax_30.get_xticklabels(), rotation=30, ha="right", fontsize=8.5)
            ax_30.grid(True, linestyle="--", alpha=0.5)
            ax_30.legend(loc="upper left", fontsize=8)

        fig.suptitle(
            f"Vector Autoregression (VAR): 1-Step vs Multi-Step ({n_short}-Day & {n_med}-Day Horizons)",
            fontsize=13,
            fontweight="bold",
            y=0.995,
        )
        plt.tight_layout()
        plot_comp_7d_30d_path = plots_dir / "forecast_comparison_7d_and_30d.png"
        safe_savefig(fig, plot_comp_7d_30d_path)
        logger.info(f"Saved 7-day and 30-day 1-step vs multi-step comparison overlay to: {plot_comp_7d_30d_path}")

        # Plot 3: Combined Overlay (Actual vs 1-Step vs Multi-Step on Same Graph)
        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 4.0 * n_rows))
        axes = axes.flatten()

        for idx, c in enumerate(cols):
            ax = axes[idx]
            ax.plot(test_orig.index, test_orig[c], label="Actual Observed", color="#1f77b4", linewidth=1.8, alpha=0.9)
            ax.plot(fc_1step.index, fc_1step[c], label="1-Step Walk-Forward (Daily Update)", color="#d62728", linestyle="--", linewidth=1.4)
            ax.plot(fc_multistep.index, fc_multistep[c], label="Multi-Step Recursive (366-Day Horizon)", color="#ff7f0e", linestyle="-.", linewidth=1.5)
            ax.fill_between(
                fc_multistep.index,
                lower_multistep[c],
                upper_multistep[c],
                color="#ff7f0e",
                alpha=0.12,
                label="Multi-Step 95% CI",
            )
            r2_1 = metrics_df.loc[metrics_df["Variable"] == c, "1Step_R2"].values[0]
            r2_m = metrics_df.loc[metrics_df["Variable"] == c, "MultiStep_R2"].values[0]
            ax.set_title(f"{c} (Comparison: 1-Step R² = {r2_1:.3f} vs Multi-Step R² = {r2_m:.3f})", fontsize=11, fontweight="bold")
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel(c, fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8)

        for idx in range(n_cols, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plot_overlay_path = plots_dir / "forecast_comparison_overlay.png"
        safe_savefig(fig, plot_overlay_path)
        logger.info(f"Saved comparison overlay plot to: {plot_overlay_path}")

        # Plot 4: Forecast with Training History Context
        history_context_days = min(120, len(train_orig))
        train_slice = train_orig.iloc[-history_context_days:]

        fig, axes = plt.subplots(n_rows, 2, figsize=(16, 4.0 * n_rows))
        axes = axes.flatten()

        for idx, c in enumerate(cols):
            ax = axes[idx]
            ax.plot(train_slice.index, train_slice[c], label=f"Train History (Late {train_end_yr})", color="#555555", alpha=0.75, linewidth=1.2)
            ax.plot(test_orig.index, test_orig[c], label=f"Actual Test ({test_yr})", color="#1f77b4", linewidth=1.6)
            ax.plot(fc_multistep.index, fc_multistep[c], label="Multi-Step Forecast", color="#ff7f0e", linestyle="--", linewidth=1.6)
            ax.fill_between(
                fc_multistep.index,
                lower_multistep[c],
                upper_multistep[c],
                color="#ff7f0e",
                alpha=0.15,
                label="95% CI",
            )
            ax.axvline(test_orig.index[0], color="black", linestyle=":", linewidth=1.5, label=f"Forecast Start ({test_start_str})")
            ax.set_title(f"{c} (Multi-Step Trajectory with Late {train_end_yr} History)", fontsize=11, fontweight="bold")
            ax.set_xlabel("Date", fontsize=9)
            ax.set_ylabel(c, fontsize=9)
            ax.grid(True, linestyle="--", alpha=0.5)
            ax.legend(loc="upper left", fontsize=8)

        for idx in range(n_cols, len(axes)):
            fig.delaxes(axes[idx])

        plt.tight_layout()
        plot_hist_path = plots_dir / "forecast_multistep_with_history.png"
        safe_savefig(fig, plot_hist_path)
        logger.info(f"Saved multi-step with history plot to: {plot_hist_path}")

        # Plot 3: Impulse Response Functions (IRF)
        try:
            irf = var_results.irf(10)
            fig_irf = irf.plot(orth=False)
            fig_irf.set_size_inches(14, 10)
            irf_path = plots_dir / "impulse_response_functions.png"
            fig_irf.savefig(irf_path, dpi=200)
            plt.close("all")
            logger.info(f"Saved IRF plot to: {irf_path}")
        except Exception as e:
            logger.warning(f"Could not generate IRF plot: {e}")

        # Plot 4: Forecast Error Variance Decomposition (FEVD)
        try:
            fevd = var_results.fevd(10)
            fig_fevd = fevd.plot()
            fig_fevd.set_size_inches(14, 10)
            fevd_path = plots_dir / "variance_decomposition_fevd.png"
            fig_fevd.savefig(fevd_path, dpi=200)
            plt.close("all")
            logger.info(f"Saved FEVD plot to: {fevd_path}")
        except Exception as e:
            logger.warning(f"Could not generate FEVD plot: {e}")

        # Plot 5: Granger Causality Heatmap
        try:
            fig, ax = plt.subplots(figsize=(8, 6.5))
            cax = ax.matshow(gc_pvalues_matrix, cmap="RdYlGn_r", vmin=0, vmax=0.1)
            fig.colorbar(cax, label="p-value (Red < 0.05 indicates causality)")
            ax.set_xticks(range(len(cols)))
            ax.set_yticks(range(len(cols)))
            ax.set_xticklabels(cols, rotation=30, ha="left", fontsize=9)
            ax.set_yticklabels(cols, fontsize=9)
            ax.set_xlabel("Causing Variable", fontweight="bold", labelpad=10)
            ax.set_ylabel("Caused Variable", fontweight="bold")
            ax.set_title("Granger Causality Matrix (p-values)", fontsize=11, pad=15)

            for i in range(len(cols)):
                for j in range(len(cols)):
                    val = gc_pvalues_matrix.iloc[i, j]
                    if not np.isnan(val):
                        text = f"{val:.3f}" if val >= 0.001 else "<0.001"
                        color = "white" if val < 0.05 else "black"
                        ax.text(j, i, text, ha="center", va="center", color=color, fontsize=9, fontweight="bold")

            plt.tight_layout()
            gc_path = plots_dir / "granger_causality_matrix.png"
            plt.savefig(gc_path, dpi=200)
            plt.close(fig)
            logger.info(f"Saved Granger Causality heatmap to: {gc_path}")
        except Exception as e:
            logger.warning(f"Could not generate Granger causality heatmap: {e}")

        # Plot 6: Residual Diagnostics
        try:
            fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3 * n_rows))
            axes = axes.flatten()
            for idx, c in enumerate(cols):
                ax = axes[idx]
                ax.plot(var_results.resid.index, var_results.resid[c], color="#2ca02c", linewidth=0.8)
                ax.axhline(0, color="black", linestyle="--", alpha=0.6)
                ax.set_title(f"Residuals: {c}", fontsize=10, fontweight="bold")
                ax.grid(True, linestyle="--", alpha=0.5)

            for idx in range(n_cols, len(axes)):
                fig.delaxes(axes[idx])

            plt.tight_layout()
            resid_path = plots_dir / "residuals_diagnostic.png"
            plt.savefig(resid_path, dpi=200)
            plt.close(fig)
            logger.info(f"Saved residuals plot to: {resid_path}")
        except Exception as e:
            logger.warning(f"Could not generate residuals plot: {e}")

    logger.info(f"\nAll VAR results saved to: {output_dir.resolve()}")
    return metrics_df


def parse_arguments():
    parser = argparse.ArgumentParser(
        description="Fit Vector Autoregression (VAR) strictly on data/era5_daily.csv."
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Path to CSV dataset (default: searches data/era5_daily.csv)",
    )
    parser.add_argument(
        "--date_col",
        type=str,
        default="time",
        help="Timestamp/Date column name (default: 'time')",
    )
    parser.add_argument(
        "--train_years",
        type=int,
        nargs="+",
        default=[2018, 2019],
        help="Calendar years for training (default: 2018 2019)",
    )
    parser.add_argument(
        "--test_years",
        type=int,
        nargs="+",
        default=[2020],
        help="Calendar years for testing (default: 2020)",
    )
    parser.add_argument(
        "--test_size",
        type=int,
        default=None,
        help="Fallback test size (days) if year splitting is not used",
    )
    parser.add_argument(
        "--lags",
        type=int,
        default=None,
        help="Explicit lag order p (if not given, auto-selected)",
    )
    parser.add_argument(
        "--ic",
        type=str,
        default="aic",
        choices=["bic", "aic", "hqic", "fpe"],
        help="Information criterion for lag selection (default: 'aic')",
    )
    parser.add_argument(
        "--maxlags",
        type=int,
        default=14,
        help="Maximum lag order evaluated during selection (default: 14)",
    )
    parser.add_argument(
        "--auto_diff",
        action="store_true",
        help="Enable automatic 1st differencing if any series fails ADF (default: fit on levels with Fourier seasonality)",
    )
    parser.add_argument(
        "--no_diff",
        action="store_true",
        help="Bypass automatic differencing and fit directly on level data",
    )
    parser.add_argument(
        "--fourier_harmonics",
        type=int,
        default=2,
        help="Number of yearly Fourier seasonal harmonics as exogenous regressors (default: 2, 0 to disable)",
    )
    parser.add_argument(
        "--no_clip",
        action="store_true",
        help="Disable physical bounds clipping on forecasts",
    )
    parser.add_argument(
        "--force_diff",
        action="store_true",
        help="Force 1st differencing regardless of ADF test result",
    )
    parser.add_argument(
        "--short_horizon",
        type=int,
        default=7,
        help="Short-term multistep forecast horizon in days (default: 7)",
    )
    parser.add_argument(
        "--medium_horizon",
        type=int,
        default=30,
        help="Medium-term multistep forecast horizon in days (default: 30)",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default="VAR/output",
        help="Output directory (default: 'VAR/output')",
    )
    parser.add_argument(
        "--no_plots",
        action="store_true",
        help="Disable saving visualization plots",
    )
    parser.add_argument(
        "--features",
        type=str,
        nargs="+",
        default=None,
        help="Specific feature columns to include (default: all numeric columns)",
    )
    return parser.parse_args()


def main():
    args = parse_arguments()
    data_path = resolve_data_path(args.data)
    df = load_and_preprocess_data(data_path, date_col=args.date_col, features=args.features)

    run_var_experiment(
        df=df,
        train_years=tuple(args.train_years) if args.train_years else None,
        test_years=tuple(args.test_years) if args.test_years else None,
        test_size=args.test_size,
        auto_diff=args.auto_diff and not args.no_diff,
        force_diff=args.force_diff,
        selected_lag=args.lags,
        ic_criterion=args.ic,
        maxlags=args.maxlags,
        fourier_harmonics=args.fourier_harmonics,
        clip_bounds=not args.no_clip,
        output_dir=Path(args.output_dir),
        save_plots=not args.no_plots,
        short_horizon=args.short_horizon,
        medium_horizon=args.medium_horizon,
    )


if __name__ == "__main__":
    main()
