"""
NeuralProphet Forecasting Pipeline for ERA5 Meteorological Data.
Trains on 2 years (2018-2019) and tests on the last year (2020).
"""

import os
import sys
import logging
import argparse
import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Suppress excessive logging
logging.getLogger("NP").setLevel(logging.WARNING)
logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)

# PyTorch 2.6+ compatibility patch for NeuralProphet checkpoints
import torch
_orig_load = torch.load
def _custom_load(*args, **kwargs):
    kwargs['weights_only'] = False
    return _orig_load(*args, **kwargs)
torch.load = _custom_load

# Pandas 2.2+ compatibility patch for NeuralProphet missing data handling with n_lags > 0
_orig_df_drop = pd.DataFrame.drop
def _safe_df_drop(self, *args, **kwargs):
    if "columns" in kwargs and kwargs["columns"] == ["ID"]:
        kwargs["errors"] = "ignore"
    elif len(args) > 0 and args[0] == ["ID"]:
        kwargs["errors"] = "ignore"
    return _orig_df_drop(self, *args, **kwargs)
pd.DataFrame.drop = _safe_df_drop

# PyTorch Lightning / OmegaConf compatibility patch for NeuralProphet hparams YAML serialization
try:
    import pytorch_lightning.core.saving as _pl_saving
    import pytorch_lightning.loggers.tensorboard as _pl_tb
    _orig_save_hparams = _pl_saving.save_hparams_to_yaml
    def _safe_save_hparams(config_yaml, hparams, use_omegaconf=True):
        try:
            return _orig_save_hparams(config_yaml, hparams, use_omegaconf=use_omegaconf)
        except Exception:
            pass
    _pl_saving.save_hparams_to_yaml = _safe_save_hparams
    _pl_tb.save_hparams_to_yaml = _safe_save_hparams
except Exception:
    pass

from neuralprophet import NeuralProphet, set_random_seed
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def safe_mape(y_true, y_pred, epsilon=1e-5):
    """Calculates Mean Absolute Percentage Error, filtering near-zero true values."""
    denom = np.where(np.abs(y_true) < epsilon, np.nan, np.abs(y_true))
    pe = np.abs((y_true - y_pred) / denom)
    valid_pe = pe[~np.isnan(pe)]
    if len(valid_pe) == 0:
        return np.nan
    return float(np.mean(valid_pe) * 100)


def resolve_data_path(data_path="data/era5_daily.csv"):
    """Resolves data path from candidate locations whether run from root or neural_prophet."""
    if data_path and os.path.exists(data_path):
        return data_path
    candidate_paths = [
        data_path,
        os.path.join("..", data_path),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "era5_daily.csv"),
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "era5_daily.csv"),
        "d:/Avalanche research/Main/data/era5_daily.csv"
    ]
    for p in candidate_paths:
        if p and os.path.exists(p):
            return p
    raise FileNotFoundError(f"Data file not found at: {data_path} (checked candidates: {candidate_paths})")


def load_and_preprocess_data(data_path="data/era5_daily.csv", date_col="time", features=None):
    """Loads CSV and validates datetime formats and date ranges."""
    actual_path = resolve_data_path(data_path)
    df = pd.read_csv(actual_path)
    if date_col not in df.columns:
        for c in ["time", "datum", "date", "Date", "Time", "datetime", "timestamp"]:
            if c in df.columns:
                date_col = c
                break
    if date_col not in df.columns:
        raise ValueError(f"Date column '{date_col}' not found in {actual_path}")
    if date_col != "time":
        df = df.rename(columns={date_col: "time"})
    if features:
        missing = [f for f in features if f not in df.columns]
        if missing:
            raise ValueError(f"Requested features not found in dataset: {missing}")
        df = df[["time"] + list(features)].copy()
    df['time'] = pd.to_datetime(df['time'])
    df = df.sort_values('time').reset_index(drop=True)
    return df


def train_and_evaluate_variable(
    df,
    target_col,
    regressors="all_other",
    train_end="2019-12-31",
    test_start="2020-01-01",
    n_lags=7,
    epochs=50,
    learning_rate=0.03,
    output_dir="output",
    seed=42
):
    """
    Fits NeuralProphet on 2018-2019 and forecasts 2020 test year,
    optionally incorporating AR-Net auto-regression (n_lags) and exogenous regressors.
    Returns metrics dict, test forecast dataframe, and model.
    """
    if seed is not None:
        set_random_seed(seed)

    print(f"\n{'='*70}")
    print(f" Modeling Target Variable: {target_col}")
    print(f"{'='*70}")

    # Determine regressor columns
    if regressors in [None, "none", "None", ""]:
        regressor_cols = []
    elif regressors in ["all_other", "all"]:
        regressor_cols = [c for c in df.columns if c not in ['time', target_col]]
    elif isinstance(regressors, str):
        regressor_cols = [r.strip() for r in regressors.split(',') if r.strip() in df.columns and r.strip() != target_col]
    elif isinstance(regressors, list):
        regressor_cols = [r for r in regressors if r in df.columns and r != target_col]
    else:
        regressor_cols = []

    if regressor_cols:
        print(f"  Exogenous regressors ({len(regressor_cols)}): {regressor_cols}")
    else:
        print("  Exogenous regressors: None (Univariate mode)")

    if n_lags > 0:
        print(f"  Auto-Regression (AR-Net): Enabled (n_lags={n_lags})")
    else:
        print("  Auto-Regression (AR-Net): Disabled (n_lags=0)")

    # Prepare NeuralProphet dataframe format: 'ds', 'y', and regressors
    cols_to_use = ['time', target_col] + regressor_cols
    df_np = df[cols_to_use].rename(columns={'time': 'ds', target_col: 'y'})

    # Split into 2 years train (2018-2019) and last year test (2020)
    train_df = df_np[df_np['ds'] <= train_end].copy().reset_index(drop=True)
    test_df = df_np[df_np['ds'] >= test_start].copy().reset_index(drop=True)

    print(f"Dataset summary:")
    print(f"  Training period: {train_df['ds'].min().strftime('%Y-%m-%d')} to {train_df['ds'].max().strftime('%Y-%m-%d')} ({len(train_df)} days)")
    print(f"  Testing period:  {test_df['ds'].min().strftime('%Y-%m-%d')} to {test_df['ds'].max().strftime('%Y-%m-%d')} ({len(test_df)} days)")

    # Model configuration
    model_params = {
        "growth": "linear",
        "yearly_seasonality": True,
        "weekly_seasonality": False,
        "daily_seasonality": False,
        "n_changepoints": 10,
        "learning_rate": learning_rate,
        "epochs": epochs,
        "batch_size": 32
    }
    if n_lags > 0:
        model_params["n_lags"] = n_lags

    model = NeuralProphet(**model_params)

    # Register future regressors
    for reg in regressor_cols:
        model.add_future_regressor(reg)

    # Train model
    print(f"Training NeuralProphet ({epochs} epochs, lr={learning_rate}, n_lags={n_lags})...")
    model.fit(train_df, freq='D')

    # Out-of-sample forecast for the 2020 testing horizon
    if n_lags > 0:
        # For AR-Net autoregression, evaluate predictions over the test period using historical lags.
        # Append 1 extra row at the end (with forward-filled regressors) so NeuralProphet evaluates the final test day.
        last_dt = test_df['ds'].max()
        extra_row_dict = {'ds': [last_dt + pd.Timedelta(days=1)], 'y': [np.nan]}
        for reg in regressor_cols:
            extra_row_dict[reg] = [test_df[reg].iloc[-1]]
        df_for_pred = pd.concat([df_np, pd.DataFrame(extra_row_dict)], ignore_index=True)

        full_forecast = model.predict(df_for_pred)
        forecast_test = full_forecast[
            (full_forecast['ds'] >= test_start) & (full_forecast['ds'] <= test_df['ds'].max())
        ].copy().reset_index(drop=True)
    else:
        if regressor_cols:
            regressors_test = test_df[['ds'] + regressor_cols]
            future = model.make_future_dataframe(train_df, regressors_df=regressors_test, periods=len(test_df))
        else:
            future = model.make_future_dataframe(train_df, periods=len(test_df))
        forecast_test = model.predict(future)

    # Align predictions with ground truth test set
    forecast_test['actual'] = test_df['y'].values
    forecast_test['residual'] = forecast_test['actual'] - forecast_test['yhat1']

    # Evaluation metrics
    y_true = forecast_test['actual'].values
    y_pred = forecast_test['yhat1'].values

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = safe_mape(y_true, y_pred)
    corr = float(np.corrcoef(y_true, y_pred)[0, 1])

    metrics = {
        "variable": target_col,
        "n_lags": n_lags,
        "regressors": "+".join(regressor_cols) if regressor_cols else "None",
        "train_samples": len(train_df),
        "test_samples": len(test_df),
        "MAE": round(mae, 4),
        "RMSE": round(rmse, 4),
        "R2_Score": round(r2, 4),
        "MAPE_percent": round(mape, 2) if not np.isnan(mape) else None,
        "Pearson_r": round(corr, 4)
    }

    test_yr = test_df['ds'].dt.year.min()
    print(f"Test Set Evaluation Results (Year {test_yr}):")
    print(f"  MAE:        {mae:.4f}")
    print(f"  RMSE:       {rmse:.4f}")
    print(f"  R2 Score:   {r2:.4f}")
    print(f"  MAPE:       {mape:.2f}%" if not np.isnan(mape) else "  MAPE:       N/A")
    print(f"  Pearson r:  {corr:.4f}")

    # Generate Visualization Plots
    generate_variable_plots(train_df, test_df, forecast_test, target_col, metrics, output_dir)

    # Save predictions CSV (including regressors, AR components, and trend/seasonality)
    save_cols = ['ds', 'actual', 'yhat1', 'residual', 'trend', 'season_yearly']
    if 'ar1' in forecast_test.columns:
        save_cols.append('ar1')
    elif 'ar' in forecast_test.columns:
        save_cols.append('ar')
    for c in forecast_test.columns:
        if (c.startswith('future_regressor') or c in regressor_cols) and c not in save_cols:
            save_cols.append(c)
    save_cols = [c for c in save_cols if c in forecast_test.columns]

    pred_csv_path = os.path.join(output_dir, f"forecast_test_{target_col}.csv")
    forecast_test[save_cols].to_csv(pred_csv_path, index=False)
    print(f"Saved test predictions: {pred_csv_path}")

    return metrics, forecast_test, model


def generate_variable_plots(train_df, test_df, forecast_test, target_col, metrics, output_dir):
    """Generates professional evaluation plots for the variable."""
    fig_dir = os.path.join(output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    train_yr_min = pd.to_datetime(train_df['ds']).dt.year.min()
    train_yr_max = pd.to_datetime(train_df['ds']).dt.year.max()
    train_yr_lbl = f"{train_yr_min}-{train_yr_max}" if train_yr_min != train_yr_max else str(train_yr_min)
    test_yr_min = pd.to_datetime(test_df['ds']).dt.year.min()
    test_yr_max = pd.to_datetime(test_df['ds']).dt.year.max()
    test_yr_lbl = f"{test_yr_min}-{test_yr_max}" if test_yr_min != test_yr_max else str(test_yr_min)
    split_date = pd.to_datetime(test_df['ds'].iloc[0])
    split_str = split_date.strftime('%Y-%m-%d')

    # 1. Full timeline plot (Train actual + Test actual + Test forecast)
    fig, ax = plt.subplots(figsize=(14, 6), dpi=300)
    ax.plot(pd.to_datetime(train_df['ds']), train_df['y'], label=f'Train Actual ({train_yr_lbl})', color='#1f77b4', linewidth=1.2, alpha=0.85)
    ax.plot(pd.to_datetime(test_df['ds']), test_df['y'], label=f'Test Actual ({test_yr_lbl})', color='#2ca02c', linewidth=1.4, alpha=0.9)
    ax.plot(pd.to_datetime(forecast_test['ds']), forecast_test['yhat1'], label=f'NeuralProphet Forecast ({test_yr_lbl})', color='#d62728', linewidth=1.6, linestyle='--')

    ax.axvline(x=split_date, color='#555555', linestyle=':', linewidth=1.5, label=f'Train/Test Split ({split_str})')

    title_text = f"NeuralProphet: Full Timeline & Test Forecast for {target_col}\n" \
                 f"Test Performance: MAE={metrics['MAE']:.2f} | RMSE={metrics['RMSE']:.2f} | R2={metrics['R2_Score']:.2f}"
    ax.set_title(title_text, fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Date", fontsize=11, labelpad=8)
    ax.set_ylabel(target_col, fontsize=11, labelpad=8)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.grid(True, linestyle='--', alpha=0.5)
    ax.legend(loc='upper right', frameon=True, framealpha=0.9)
    plt.tight_layout()
    full_plot_path = os.path.join(fig_dir, f"full_timeline_{target_col}.png")
    fig.savefig(full_plot_path)
    plt.close(fig)

    # 2. Zoomed-in Test Year Evaluation Plot with Residuals
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), dpi=300, gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    
    dates_2020 = pd.to_datetime(forecast_test['ds'])
    ax1.plot(dates_2020, forecast_test['actual'], label=f'Actual ({test_yr_lbl})', color='#1a1a1a', linewidth=1.5, alpha=0.9)
    ax1.plot(dates_2020, forecast_test['yhat1'], label=f'NeuralProphet Prediction ({test_yr_lbl})', color='#0066cc', linewidth=1.8, linestyle='-')
    ax1.fill_between(dates_2020, forecast_test['actual'], forecast_test['yhat1'], color='#99ccff', alpha=0.35, label='Prediction Error')

    ax1.set_title(f"Test Year ({test_yr_lbl}) Forecast vs Actual: {target_col}\n"
                  f"MAE: {metrics['MAE']:.3f} | RMSE: {metrics['RMSE']:.3f} | R2: {metrics['R2_Score']:.3f} | Pearson r: {metrics['Pearson_r']:.3f}",
                  fontsize=12, fontweight='bold', pad=10)
    ax1.set_ylabel(target_col, fontsize=11)
    ax1.grid(True, linestyle='--', alpha=0.5)
    ax1.legend(loc='upper right', frameon=True)

    # Residuals plot
    ax2.plot(dates_2020, forecast_test['residual'], color='#cc3333', linewidth=1.0, label='Residual (Actual - Predicted)')
    ax2.axhline(0, color='black', linestyle='--', linewidth=0.8)
    ax2.fill_between(dates_2020, 0, forecast_test['residual'], color='#ff9999', alpha=0.4)
    ax2.set_ylabel("Residual", fontsize=10)
    ax2.set_xlabel(f"Date ({test_yr_lbl})", fontsize=11)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax2.grid(True, linestyle='--', alpha=0.5)
    ax2.legend(loc='upper right', frameon=True)

    plt.tight_layout()
    test_plot_path = os.path.join(fig_dir, f"test_zoom_{target_col}.png")
    fig.savefig(test_plot_path)
    plt.close(fig)

    # 3. Model Components (Trend, Seasonality, AR, & Regressors)
    plot_components = []
    if 'trend' in forecast_test.columns:
        plot_components.append(('trend', 'Trend Component', '#e65100'))
    if 'season_yearly' in forecast_test.columns:
        plot_components.append(('season_yearly', 'Yearly Seasonality', '#2e7d32'))
    if 'ar1' in forecast_test.columns:
        ar_lbl = f'Auto-Regression AR-Net (n_lags={metrics.get("n_lags", "")})'
        plot_components.append(('ar1', ar_lbl, '#8e24aa'))
    elif 'ar' in forecast_test.columns:
        plot_components.append(('ar', 'Auto-Regression Component', '#8e24aa'))
    if 'future_regressors_additive' in forecast_test.columns:
        plot_components.append(('future_regressors_additive', 'Exogenous Regressors Effect', '#6a1b9a'))

    if plot_components:
        n_plots = len(plot_components)
        fig, axes = plt.subplots(n_plots, 1, figsize=(14, 3.5 * n_plots), dpi=300, sharex=True)
        if n_plots == 1:
            axes = [axes]
        
        for ax_c, (col_name, label_name, col_color) in zip(axes, plot_components):
            ax_c.plot(dates_2020, forecast_test[col_name], color=col_color, linewidth=1.8, label=label_name)
            ax_c.set_ylabel(label_name, fontsize=10)
            ax_c.grid(True, linestyle='--', alpha=0.5)
            ax_c.legend(loc='upper right', frameon=True)

        axes[0].set_title(f"NeuralProphet Components for {target_col}", fontsize=12, fontweight='bold')
        axes[-1].set_xlabel(f"Date ({test_yr_lbl})", fontsize=11)
        axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=1))
        axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))

        plt.tight_layout()
        comp_plot_path = os.path.join(fig_dir, f"components_{target_col}.png")
        fig.savefig(comp_plot_path)
        plt.close(fig)


def generate_multi_variable_overview(all_forecasts, output_dir="output"):
    """Creates a consolidated multi-panel figure comparing all variables."""
    fig_dir = os.path.join(output_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)

    variables = list(all_forecasts.keys())
    n_vars = len(variables)
    cols = 2 if n_vars > 1 else 1
    rows = (n_vars + 1) // 2
    fig, axes = plt.subplots(rows, cols, figsize=(16, 4.5 * rows), dpi=300)
    axes = np.array(axes).flatten()

    test_yr_lbl = ""
    for idx, var in enumerate(variables):
        ax = axes[idx]
        df_f = all_forecasts[var]
        dates = pd.to_datetime(df_f['ds'])
        if not test_yr_lbl and len(dates) > 0:
            y_min, y_max = dates.dt.year.min(), dates.dt.year.max()
            test_yr_lbl = f"{y_min}-{y_max}" if y_min != y_max else str(y_min)
        ax.plot(dates, df_f['actual'], label=f'Actual ({test_yr_lbl})', color='#222222', linewidth=1.3, alpha=0.85)
        ax.plot(dates, df_f['yhat1'], label='NeuralProphet Forecast', color='#d62728', linewidth=1.5, linestyle='--')
        ax.set_title(f"{var} (Test {test_yr_lbl})", fontsize=11, fontweight='bold')
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
        ax.grid(True, linestyle='--', alpha=0.5)
        ax.legend(loc='best', frameon=True, fontsize=9)

    for j in range(n_vars, len(axes)):
        fig.delaxes(axes[j])

    plt.suptitle(f"NeuralProphet Forecast vs Actual Across All Meteorological Variables (Test Year: {test_yr_lbl})",
                 fontsize=14, fontweight='bold', y=0.995)
    plt.tight_layout()
    overview_path = os.path.join(fig_dir, f"all_variables_comparison_{test_yr_lbl}.png")
    fig.savefig(overview_path)
    plt.close(fig)
    print(f"Saved consolidated overview figure: {overview_path}")


def main():
    parser = argparse.ArgumentParser(description="Apply NeuralProphet to ERA5 daily dataset.")
    parser.add_argument("--data", default="data/era5_daily.csv", help="Path to input CSV data.")
    parser.add_argument("--date_col", default="time", help="Timestamp/Date column name (default: 'time').")
    parser.add_argument("--features", nargs="+", default=None, help="Specific feature columns to include (default: all non-date columns).")
    parser.add_argument("--train_end", default="2019-12-31", help="End date for training set (YYYY-MM-DD).")
    parser.add_argument("--test_start", default="2020-01-01", help="Start date for testing set (YYYY-MM-DD).")
    parser.add_argument("--target", default="all", help="Target column to model ('all' or column name).")
    parser.add_argument("--regressors", default="all_other", help="Exogenous regressors: 'all_other' (uses all remaining features), comma-separated list of columns, or 'none'.")
    parser.add_argument("--n_lags", type=int, default=7, help="Number of lagged time steps for Auto-Regression (AR-Net). Set 0 to disable.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--lr", type=float, default=0.03, help="Learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (-1 for random).")
    parser.add_argument("--output", default="output", help="Directory to save forecasts and figures.")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)
    os.makedirs(os.path.join(args.output, "figures"), exist_ok=True)

    seed_val = None if args.seed == -1 else args.seed

    df = load_and_preprocess_data(args.data, date_col=args.date_col, features=args.features)
    available_cols = [c for c in df.columns if c != 'time']
    print(f"Loaded {len(df)} daily records from {args.data}")
    print(f"Available meteorological features: {available_cols}")

    targets_to_run = available_cols if args.target.lower() == "all" else [args.target]

    all_metrics = []
    all_forecasts = {}

    for target in targets_to_run:
        if target not in available_cols:
            print(f"Warning: Target '{target}' not found in dataset. Skipping.")
            continue

        metrics, forecast_test, _ = train_and_evaluate_variable(
            df=df,
            target_col=target,
            regressors=args.regressors,
            train_end=args.train_end,
            test_start=args.test_start,
            n_lags=args.n_lags,
            epochs=args.epochs,
            learning_rate=args.lr,
            output_dir=args.output,
            seed=seed_val
        )
        all_metrics.append(metrics)
        all_forecasts[target] = forecast_test

    # Save summary metrics table
    summary_df = pd.DataFrame(all_metrics)
    summary_path = os.path.join(args.output, "metrics_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved overall metrics summary: {summary_path}")

    # Generate consolidated multi-variable figure if multiple targets were run
    if len(all_forecasts) > 1:
        generate_multi_variable_overview(all_forecasts, args.output)

    print("\n" + "="*70)
    print(f"FINAL SUMMARY OF TEST PERFORMANCE ({args.test_start[:4]} Out-of-Sample)")
    print("="*70)
    print(summary_df.to_string(index=False))
    print("="*70)
    print("NeuralProphet execution completed successfully!")


if __name__ == "__main__":
    main()
