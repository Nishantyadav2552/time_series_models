"""
NeuralProphet + Ridge-VAR Residual Hybrid (Decomposition-VARX Hybrid) Forecasting Pipeline.

4-Step Hybrid Architecture:
  Stage A - Univariate Decomposition (NeuralProphet, n_lags=0, growth='off', weekly=False):
      Fits drift-free yearly seasonality + level per variable with zero recursive error compounding.
  Stage B - Residual & Precursor Extraction:
      R_t = Y_t - Y_hat_NP_t (mean-zero, stationary coupled weather anomalies),
      optionally augmented with atmospheric precursor anomalies (e.g., surface pressure, wind speed).
  Stage C - Direct Multi-Horizon Regularized Multivariate VAR (Ridge-VARX):
      Fits L2-regularized RidgeCV multi-output VAR per horizon h = 1..7 directly on standardized
      lagged residuals (eliminating both OLS cross-lag overfitting and recursive drift).
  Stage D - Reconstruction:
      Y_hat_Hybrid_{t+h} = Y_hat_NP_{t+h} + R_hat_VAR_{t+h} (+ physical bounds clamping).
"""

import os
import logging
import argparse
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
logging.getLogger("NP").setLevel(logging.WARNING)
logging.getLogger("pytorch_lightning").setLevel(logging.WARNING)

import numpy as np
if not hasattr(np, "NaN"):
    np.NaN = np.nan

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# PyTorch 2.6+ compatibility patch
import torch
_orig_load = torch.load
def _custom_load(*args, **kwargs):
    kwargs["weights_only"] = False
    return _orig_load(*args, **kwargs)
torch.load = _custom_load

# Pandas 2.2+ compatibility patch
_orig_df_drop = pd.DataFrame.drop
def _safe_df_drop(self, *args, **kwargs):
    if "columns" in kwargs and kwargs["columns"] == ["ID"]:
        kwargs["errors"] = "ignore"
    elif len(args) > 0 and args[0] == ["ID"]:
        kwargs["errors"] = "ignore"
    return _orig_df_drop(self, *args, **kwargs)
pd.DataFrame.drop = _safe_df_drop

# PyTorch Lightning / OmegaConf compatibility patch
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
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import adfuller
from statsmodels.stats.stattools import durbin_watson
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("Hybrid_NP_VAR")


logger = setup_logger()


def resolve_data_path(data_arg: str = None) -> Path:
    if data_arg and os.path.exists(data_arg):
        return Path(data_arg).resolve()
    candidate_paths = [
        Path("combined_output.csv"),
        Path("../combined_output.csv"),
        Path("data/era5_daily.csv"),
        Path("../data/era5_daily.csv"),
        Path(__file__).resolve().parent.parent / "combined_output.csv",
    ]
    for p in candidate_paths:
        if p.exists():
            return p.resolve()
    raise FileNotFoundError(f"Could not find dataset '{data_arg}'.")


def load_and_preprocess_data(
    file_path: Path, date_col: str = None, freq: str = "D", features: list = None, exog_cols: list = None
):
    logger.info(f"Loading data from: {file_path}")
    df = pd.read_csv(file_path)

    if date_col is None or date_col not in df.columns:
        for c in ["datum", "time", "date", "Date", "Time", "datetime", "timestamp"]:
            if c in df.columns:
                date_col = c
                break
    if date_col not in df.columns:
        raise ValueError(f"Date column not found in {file_path}")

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
        raise ValueError("No numeric features found for Hybrid modeling.")

    # Load optional exogenous atmospheric precursors not already in target features
    exog_df = None
    if exog_cols:
        avail_exog = [c for c in exog_cols if c in df.columns and c not in numeric_df.columns]
        if avail_exog:
            exog_df = df[avail_exog].select_dtypes(include=[np.number]).copy()
            logger.info(f"Loaded atmospheric precursor columns: {avail_exog}")

    try:
        numeric_df = numeric_df.asfreq(freq)
        if exog_df is not None:
            exog_df = exog_df.asfreq(freq)
    except Exception as e:
        logger.debug(f"Frequency enforcement info: {e}")

    if numeric_df.isnull().any().any():
        numeric_df = numeric_df.interpolate(method="time").bfill().ffill()
    if exog_df is not None and exog_df.isnull().any().any():
        exog_df = exog_df.interpolate(method="time").bfill().ffill()

    logger.info(f"Loaded {numeric_df.shape[0]} observations across {numeric_df.shape[1]} target variables.")
    logger.info(f"Variables: {list(numeric_df.columns)}")
    logger.info(f"Date range: {numeric_df.index.min().date()} to {numeric_df.index.max().date()}")
    return numeric_df, exog_df


def split_by_years(df: pd.DataFrame, train_years=None, test_years=None):
    data_years = sorted(list(df.index.year.unique()))
    if train_years is None and test_years is None:
        test_years = [data_years[-1]]
        train_years = data_years[:-1]

    train_df = df[df.index.year.isin(train_years)].copy()
    test_df = df[df.index.year.isin(test_years)].copy()
    return train_df, test_df


def clip_physical_bounds(arr: np.ndarray, cols: list) -> np.ndarray:
    out = arr.copy()
    for idx, col in enumerate(cols):
        low_col = col.lower()
        if "relative_humidity" in low_col:
            out[..., idx] = np.clip(out[..., idx], 0.0, 100.0)
        elif any(k in low_col for k in ("snowfall", "snow_depth", "total_precipitation", "solar_radiation")):
            out[..., idx] = np.clip(out[..., idx], 0.0, None)
    return out


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    denom = np.abs(actual)
    mask = denom > 1e-4
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / denom[mask])) * 100) if np.sum(mask) > 0 else np.nan
    r2 = float(r2_score(actual, predicted))
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "R2": r2}


def adf_check(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in df.columns:
        res = adfuller(df[col].dropna(), autolag="AIC")
        rows.append({
            "Variable": col,
            "ADF_Statistic": round(float(res[0]), 4),
            "p_value": float(res[1]),
            "Stationary": bool(res[1] < 0.05),
        })
    return pd.DataFrame(rows)


def run_hybrid_pipeline(
    df: pd.DataFrame,
    exog_df: pd.DataFrame = None,
    train_years=None,
    test_years=None,
    horizon: int = 7,
    growth: str = "off",
    np_epochs: int = 60,
    np_lr: float = 0.05,
    weekly_seasonality: bool = False,
    var_mode: str = "ridge_direct",
    var_lag: int = 10,
    var_ic: str = "aic",
    var_maxlags: int = 14,
    seed: int = 42,
    output_dir: Path = Path("Hybrid_NP_VAR/output"),
    var_metrics_path: Path = None,
    rnn_metrics_path: Path = None,
    seq2seq_metrics_path: Path = None,
):
    set_random_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    cols = list(df.columns)
    n_targets = len(cols)
    train_df, test_df = split_by_years(df, train_years=train_years, test_years=test_years)
    logger.info(f"Split -> Train ({len(train_df)} rows), Test ({len(test_df)} rows)")

    # =========================================================================
    # STAGE A: Univariate Decomposition (NeuralProphet, n_lags=0)
    # =========================================================================
    logger.info(
        f"\n=== STAGE A: Fitting Univariate NeuralProphet Backbones "
        f"(n_lags=0, growth='{growth}', weekly={weekly_seasonality}) ==="
    )
    np_train_preds = pd.DataFrame(index=train_df.index, columns=cols, dtype=float)
    np_test_preds = pd.DataFrame(index=test_df.index, columns=cols, dtype=float)

    for col in cols:
        set_random_seed(seed)
        logger.info(f"  -> Fitting NeuralProphet backbone for: {col}")
        df_tr_np = pd.DataFrame({"ds": train_df.index, "y": train_df[col].values})
        df_te_np = pd.DataFrame({"ds": test_df.index, "y": np.nan})

        m = NeuralProphet(
            growth=growth,
            yearly_seasonality=True,
            weekly_seasonality=weekly_seasonality,
            daily_seasonality=False,
            n_changepoints=10 if growth == "linear" else 0,
            n_lags=0,
            learning_rate=np_lr,
            epochs=np_epochs,
            batch_size=32,
        )
        m.fit(df_tr_np, freq="D")

        fc_tr = m.predict(df_tr_np)
        fc_te = m.predict(df_te_np)
        np_train_preds[col] = fc_tr["yhat1"].values
        np_test_preds[col] = fc_te["yhat1"].values

    # =========================================================================
    # STAGE B: Residual & Exogenous Precursor Extraction
    # =========================================================================
    logger.info("\n=== STAGE B: Extracting Multivariate Residuals ===")
    resid_train = train_df - np_train_preds
    resid_test = test_df - np_test_preds

    adf_df = adf_check(resid_train)
    logger.info("ADF Stationarity Check on NeuralProphet Residuals:")
    print(adf_df.to_string(index=False))
    adf_df.to_csv(output_dir / "residual_adf_stationarity.csv", index=False)

    # Optional exogenous atmospheric precursor anomalies
    if exog_df is not None and not exog_df.empty:
        ex_tr, ex_te = split_by_years(exog_df, train_years=train_years, test_years=test_years)
        ex_mean = ex_tr.mean()
        ex_res_tr = (ex_tr - ex_mean).values
        ex_res_te = (ex_te - ex_mean).values
        R_train_full = np.hstack([resid_train.values, ex_res_tr])
        R_test_full = np.hstack([resid_test.values, ex_res_te])
    else:
        R_train_full = resid_train.values
        R_test_full = resid_test.values

    # =========================================================================
    # STAGE C: Multivariate Residual Modeling (VAR / Direct Ridge-VARX)
    # =========================================================================
    logger.info(f"\n=== STAGE C: Fitting Multivariate Residual Model (mode={var_mode}) ===")

    # Always compute standard VAR Durbin-Watson diagnostics for interpretability
    var_diag_model = VAR(resid_train)
    maxlags_diag = min(var_maxlags, max(2, int((len(resid_train) - 1) / (n_targets * 3))))
    order_sel = var_diag_model.select_order(maxlags=maxlags_diag)
    lag_map = {"aic": order_sel.aic, "bic": order_sel.bic, "hqic": order_sel.hqic, "fpe": order_sel.fpe}
    diag_lag = max(1, lag_map.get(var_ic.lower(), order_sel.aic))
    var_res = var_diag_model.fit(diag_lag)
    dw_vals = durbin_watson(var_res.resid)
    dw_df = pd.DataFrame({"Variable": cols, "Durbin_Watson": [round(float(v), 4) for v in dw_vals]})
    dw_df.to_csv(output_dir / "residual_var_durbin_watson.csv", index=False)

    n_eval_windows = len(test_df) - horizon + 1
    resid_1d_preds = np.zeros((len(test_df), n_targets), dtype=np.float64)
    resid_multi_preds = np.zeros((n_eval_windows, horizon, n_targets), dtype=np.float64)

    if var_mode == "ridge_direct":
        lag = var_lag
        scaler = StandardScaler()
        R_tr_s = scaler.fit_transform(R_train_full)
        R_te_s = scaler.transform(R_test_full)

        X_tr_list = []
        Y_tr_by_h = {h: [] for h in range(1, horizon + 1)}
        for i in range(lag, len(R_tr_s) - horizon + 1):
            X_tr_list.append(R_tr_s[i - lag : i].flatten())
            for h in range(1, horizon + 1):
                Y_tr_by_h[h].append(resid_train.values[i + h - 1])
        X_tr_mat = np.array(X_tr_list, dtype=np.float64)

        R_comb_s = np.vstack([R_tr_s[-lag:], R_te_s])
        X_te_multi = np.array([R_comb_s[i : i + lag].flatten() for i in range(n_eval_windows)], dtype=np.float64)
        X_te_1d = np.array([R_comb_s[i : i + lag].flatten() for i in range(len(test_df))], dtype=np.float64)

        alphas = np.logspace(-1, 4, 24)
        chosen_alphas = {}
        for h in range(1, horizon + 1):
            reg = RidgeCV(alphas=alphas).fit(X_tr_mat, np.array(Y_tr_by_h[h], dtype=np.float64))
            chosen_alphas[h] = round(float(reg.alpha_), 2)
            resid_multi_preds[:, h - 1, :] = reg.predict(X_te_multi)
            if h == 1:
                resid_1d_preds = reg.predict(X_te_1d)
        logger.info(f"Direct Multi-Horizon Ridge-VARX trained (lag={lag}, selected alphas={chosen_alphas})")
    else:
        lag = diag_lag
        logger.info(f"Using recursive OLS VAR(p={lag}) via {var_ic.upper()}")
        for i in range(len(test_df)):
            inp = resid_train.values[-lag:] if i == 0 else pd.concat([resid_train, resid_test.iloc[:i]]).values[-lag:]
            resid_1d_preds[i] = var_res.forecast(inp, steps=1)[0]
        for i in range(n_eval_windows):
            inp = resid_train.values[-lag:] if i == 0 else pd.concat([resid_train, resid_test.iloc[:i]]).values[-lag:]
            resid_multi_preds[i] = var_res.forecast(inp, steps=horizon)

    # =========================================================================
    # STAGE D: Reconstruction (Y_hat_Hybrid = Y_hat_NP + R_hat_VAR)
    # =========================================================================
    logger.info("\n=== STAGE D: Reconstructing Hybrid Forecasts & Evaluating ===")
    hybrid_1d = clip_physical_bounds(np_test_preds.values + resid_1d_preds, cols)
    np_only_1d = clip_physical_bounds(np_test_preds.values, cols)

    np_multi_windows = np.array(
        [np_test_preds.values[i : i + horizon] for i in range(n_eval_windows)], dtype=np.float64
    )
    hybrid_multi = clip_physical_bounds(np_multi_windows + resid_multi_preds, cols)
    np_only_multi = clip_physical_bounds(np_multi_windows, cols)

    hybrid_1d_df = pd.DataFrame(hybrid_1d, index=test_df.index, columns=cols)
    hybrid_7d_first_df = pd.DataFrame(hybrid_multi[0], index=test_df.index[:horizon], columns=cols)
    np_7d_first_df = pd.DataFrame(np_only_multi[0], index=test_df.index[:horizon], columns=cols)

    horizon_records = []
    summary_records = []

    for c_idx, col in enumerate(cols):
        m_1d_hyb = compute_metrics(test_df[col].values, hybrid_1d[:, c_idx])
        m_1d_np = compute_metrics(test_df[col].values, np_only_1d[:, c_idx])
        m_first7 = compute_metrics(test_df[col].values[:horizon], hybrid_multi[0, :, c_idx])

        h_maes, h_rmses, h_r2s = [], [], []
        np_h_r2s = []
        for h in range(horizon):
            actual_h = test_df[col].values[h : h + n_eval_windows]
            mh = compute_metrics(actual_h, hybrid_multi[:, h, c_idx])
            mnp = compute_metrics(actual_h, np_only_multi[:, h, c_idx])
            h_maes.append(mh["MAE"])
            h_rmses.append(mh["RMSE"])
            h_r2s.append(mh["R2"])
            np_h_r2s.append(mnp["R2"])
            horizon_records.append({
                "Model": "Hybrid_NP_VAR",
                "Variable": col,
                "Horizon_Day": h + 1,
                "MAE": mh["MAE"],
                "RMSE": mh["RMSE"],
                "MAPE(%)": mh["MAPE(%)"],
                "R2": mh["R2"],
                "NP_Backbone_MAE": mnp["MAE"],
                "NP_Backbone_R2": mnp["R2"],
            })

        summary_records.append({
            "Model": "Hybrid_NP_VAR",
            "Variable": col,
            "NP_Backbone_1Day_MAE": m_1d_np["MAE"],
            "NP_Backbone_1Day_R2": m_1d_np["R2"],
            "1Day_Full_MAE": m_1d_hyb["MAE"],
            "1Day_Full_RMSE": m_1d_hyb["RMSE"],
            "1Day_Full_MAPE(%)": m_1d_hyb["MAPE(%)"],
            "1Day_Full_R2": m_1d_hyb["R2"],
            f"First_{horizon}D_MAE": m_first7["MAE"],
            f"First_{horizon}D_R2": m_first7["R2"],
            f"Mean_1to{horizon}D_MAE": float(np.mean(h_maes)),
            f"Mean_1to{horizon}D_RMSE": float(np.mean(h_rmses)),
            f"Mean_1to{horizon}D_R2": float(np.mean(h_r2s)),
            f"NP_Backbone_1to{horizon}D_R2": float(np.mean(np_h_r2s)),
            f"Day{horizon}_MAE": h_maes[-1],
            f"Day{horizon}_RMSE": h_rmses[-1],
            f"Day{horizon}_R2": h_r2s[-1],
        })

    summary_df = pd.DataFrame(summary_records)
    horizon_df = pd.DataFrame(horizon_records)
    summary_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    horizon_df.to_csv(output_dir / "horizon_metrics.csv", index=False)

    comp_1d = pd.DataFrame({"Date": test_df.index})
    for col in cols:
        comp_1d[f"{col}_actual"] = test_df[col].values
        comp_1d[f"{col}_np_backbone"] = np_test_preds[col].values
        comp_1d[f"{col}_hybrid_1day"] = hybrid_1d_df[col].values
    comp_1d.to_csv(output_dir / "forecast_test_1day.csv", index=False)

    comp_7d = pd.DataFrame({"Date": test_df.index[:horizon]})
    for col in cols:
        comp_7d[f"{col}_actual"] = test_df[col].values[:horizon]
        comp_7d[f"{col}_np_backbone"] = np_7d_first_df[col].values
        comp_7d[f"{col}_hybrid_7day"] = hybrid_7d_first_df[col].values
    comp_7d.to_csv(output_dir / f"forecast_{horizon}day_first_week.csv", index=False)

    # Save Day+horizon (e.g. 7th-day) prediction across the whole test year
    day_h_dates = test_df.index[horizon - 1 : horizon - 1 + n_eval_windows]
    comp_day_h = pd.DataFrame({"Date": day_h_dates})
    for c_idx, col in enumerate(cols):
        comp_day_h[f"{col}_actual"] = test_df[col].values[horizon - 1 : horizon - 1 + n_eval_windows]
        comp_day_h[f"{col}_np_backbone"] = np_only_multi[:, horizon - 1, c_idx]
        comp_day_h[f"{col}_hybrid_day{horizon}"] = hybrid_multi[:, horizon - 1, c_idx]
    comp_day_h.to_csv(output_dir / f"forecast_day{horizon}_whole_year.csv", index=False)

    logger.info("\n================ HYBRID (NEURALPROPHET + RIDGE-VARX) SUMMARY ================")
    display_cols = [
        "Variable", "NP_Backbone_1Day_R2", "1Day_Full_MAE", "1Day_Full_R2",
        f"Mean_1to{horizon}D_MAE", f"Mean_1to{horizon}D_R2", f"Day{horizon}_MAE", f"Day{horizon}_R2"
    ]
    print(summary_df[display_cols].to_string(index=False))

    # Cross-model comparison table
    var_df = pd.read_csv(var_metrics_path) if var_metrics_path and Path(var_metrics_path).exists() else None
    rnn_df = pd.read_csv(rnn_metrics_path) if rnn_metrics_path and Path(rnn_metrics_path).exists() else None
    s2s_df = pd.read_csv(seq2seq_metrics_path) if seq2seq_metrics_path and Path(seq2seq_metrics_path).exists() else None

    comp_rows = []
    for _, srow in summary_df.iterrows():
        col = srow["Variable"]
        row = {
            "Variable": col,
            "Hybrid_1Day_MAE": srow["1Day_Full_MAE"],
            "Hybrid_1Day_R2": srow["1Day_Full_R2"],
            f"Hybrid_{horizon}DMean_MAE": srow[f"Mean_1to{horizon}D_MAE"],
            f"Hybrid_{horizon}DMean_R2": srow[f"Mean_1to{horizon}D_R2"],
            f"Hybrid_Day{horizon}_R2": srow[f"Day{horizon}_R2"],
        }
        if var_df is not None:
            v = var_df[var_df["Variable"] == col]
            if not v.empty:
                row["VAR_1Step_MAE"] = v.iloc[0].get("1Step_MAE", np.nan)
                row["VAR_1Step_R2"] = v.iloc[0].get("1Step_R2", np.nan)
        if rnn_df is not None:
            for m_name in ("LSTM", "GRU"):
                r = rnn_df[(rnn_df["Model"] == m_name) & (rnn_df["Variable"] == col)]
                if not r.empty:
                    row[f"{m_name}_1Day_R2"] = r.iloc[0]["1Day_Full_R2"]
                    row[f"{m_name}_{horizon}DMean_R2"] = r.iloc[0].get(f"Mean_1to{horizon}D_R2", np.nan)
        if s2s_df is not None:
            s2 = s2s_df[s2s_df["Variable"] == col]
            if not s2.empty:
                row["Seq2Seq_1Day_R2"] = s2.iloc[0]["1Day_Full_R2"]
                row[f"Seq2Seq_{horizon}DMean_R2"] = s2.iloc[0].get(f"Mean_1to{horizon}D_R2", np.nan)
        comp_rows.append(row)
    pd.DataFrame(comp_rows).to_csv(output_dir / "hybrid_vs_all_comparison.csv", index=False)

    # Plots
    _generate_plots(
        cols, test_df, np_test_preds, hybrid_1d_df,
        np_7d_first_df, hybrid_7d_first_df, comp_day_h, horizon_df,
        resid_multi_preds, horizon, plots_dir
    )
    logger.info(f"All Hybrid NP+VAR results saved to: {output_dir.resolve()}")
    return summary_df, horizon_df


def _generate_plots(
    cols, test_df, np_test_preds, hybrid_1d_df,
    np_7d_first_df, hybrid_7d_first_df, comp_day_h, horizon_df,
    resid_multi_preds, horizon, plots_dir: Path
):
    n_cols = len(cols)
    n_rows = int(np.ceil(n_cols / 2))
    test_yr = str(test_df.index.year.min())

    # 1. 1-Day Full Year: Actual vs NP Backbone vs Hybrid
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows), dpi=200)
    axes = np.array(axes).flatten()
    for idx, c in enumerate(cols):
        ax = axes[idx]
        ax.plot(test_df.index, test_df[c], label=f"Actual ({test_yr})", color="#1f77b4", linewidth=1.3, alpha=0.85)
        ax.plot(test_df.index, np_test_preds[c], label="NP Backbone (Seasonality)", color="#2ca02c", linestyle=":", linewidth=1.2)
        ax.plot(test_df.index, hybrid_1d_df[c], label="Hybrid NP+VAR (1-Day)", color="#d62728", linestyle="--", linewidth=1.2)
        ax.set_title(f"{c} — Hybrid NP+VAR 1-Day ({test_yr})", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)
    for j in range(n_cols, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    fig.savefig(plots_dir / "hybrid_1day_test.png")
    plt.close(fig)

    # 2. First 7-Day Forecast: Actual vs NP Backbone vs Hybrid
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows), dpi=200)
    axes = np.array(axes).flatten()
    for idx, c in enumerate(cols):
        ax = axes[idx]
        ax.plot(test_df.index[:horizon], test_df[c].iloc[:horizon], label=f"Actual ({horizon}D)", color="#1f77b4", marker="o", linewidth=2.0)
        ax.plot(test_df.index[:horizon], np_7d_first_df[c], label="NP Backbone", color="#2ca02c", linestyle=":", marker="^", linewidth=1.5)
        ax.plot(test_df.index[:horizon], hybrid_7d_first_df[c], label="Hybrid NP+VAR", color="#d62728", linestyle="--", marker="s", linewidth=1.7)
        ax.set_title(f"{c} — First {horizon}-Day Forecast", fontsize=11, fontweight="bold")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.DayLocator())
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)
    for j in range(n_cols, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    fig.savefig(plots_dir / f"hybrid_{horizon}day_first_week.png")
    plt.close(fig)

    # 3. Horizon R2: Hybrid vs Pure NP Backbone (Days 1..7)
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.6 * n_rows), dpi=200)
    axes = np.array(axes).flatten()
    for idx, c in enumerate(cols):
        ax = axes[idx]
        sub = horizon_df[horizon_df["Variable"] == c]
        ax.plot(sub["Horizon_Day"], sub["R2"], marker="o", color="#d62728", linewidth=1.8, label="Hybrid (NP + Ridge-VARX)")
        ax.plot(sub["Horizon_Day"], sub["NP_Backbone_R2"], marker="^", color="#2ca02c", linestyle="--", linewidth=1.5, label="NP Backbone Only")
        ax.set_title(f"{c} — R² by Forecast Horizon (1–{horizon} Days)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Forecast Horizon (Days Ahead)")
        ax.set_ylabel("R²")
        ax.set_xticks(range(1, horizon + 1))
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="best", fontsize=8)
    for j in range(n_cols, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    fig.savefig(plots_dir / f"horizon_r2_1to{horizon}d.png")
    plt.close(fig)

    # 4. Mean |Residual Forecast| Decay Across Horizons 1..7
    mean_abs_resid = np.abs(resid_multi_preds).mean(axis=0)
    norm_resid = mean_abs_resid / np.maximum(mean_abs_resid[0:1, :], 1e-8)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=200)
    for c_idx, c in enumerate(cols):
        ax.plot(range(1, horizon + 1), norm_resid[:, c_idx], marker="o", linewidth=1.6, label=c)
    ax.set_title("Residual Shock Decay Relative to Day +1 (Mean |R_hat|)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Forecast Horizon (Days Ahead)")
    ax.set_ylabel("Relative Magnitude (Day +1 = 1.0)")
    ax.set_xticks(range(1, horizon + 1))
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8)
    plt.tight_layout()
    fig.savefig(plots_dir / "residual_decay_check.png")
    plt.close(fig)

    # 5. 7th-Day (Day +horizon) Prediction Across the Whole Test Year
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows), dpi=200)
    axes = np.array(axes).flatten()
    dates_h = pd.to_datetime(comp_day_h["Date"])
    for idx, c in enumerate(cols):
        ax = axes[idx]
        act_h = comp_day_h[f"{c}_actual"].values
        np_h = comp_day_h[f"{c}_np_backbone"].values
        hyb_h = comp_day_h[f"{c}_hybrid_day{horizon}"].values
        r2_h = r2_score(act_h, hyb_h)
        mae_h = mean_absolute_error(act_h, hyb_h)

        ax.plot(dates_h, act_h, label=f"Actual ({test_yr})", color="#1f77b4", linewidth=1.3, alpha=0.9)
        ax.plot(dates_h, np_h, label="NP Backbone", color="#2ca02c", linestyle=":", linewidth=1.2, alpha=0.85)
        ax.plot(dates_h, hyb_h, label=f"Hybrid NP+VAR (Day +{horizon})", color="#d62728", linestyle="--", linewidth=1.3, alpha=0.9)
        ax.set_title(f"{c} — Day +{horizon} Forecast ({test_yr}) [MAE={mae_h:.2f} | R²={r2_h:.3f}]", fontsize=10.5, fontweight="bold")
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)
    for j in range(n_cols, len(axes)):
        fig.delaxes(axes[j])
    fig.suptitle(f"Hybrid (NeuralProphet + Ridge-VARX): 7th-Day (Day +{horizon}) Prediction Across Whole Year {test_yr}", fontsize=13, fontweight="bold", y=0.995)
    plt.tight_layout()
    fig.savefig(plots_dir / f"hybrid_day{horizon}_whole_year.png")
    plt.close(fig)


def parse_arguments():
    parser = argparse.ArgumentParser(description="NeuralProphet + Ridge-VARX Residual Hybrid Forecasting Pipeline.")
    parser.add_argument("--data", type=str, default="combined_output.csv", help="Path to CSV dataset.")
    parser.add_argument("--date_col", type=str, default="datum", help="Timestamp column name.")
    parser.add_argument("--features", type=str, nargs="+", default=None, help="Target feature columns.")
    parser.add_argument("--exog_cols", type=str, nargs="+", default=["surface_pressure_daily", "wind_speed_10m_daily"], help="Optional atmospheric precursor columns.")
    parser.add_argument("--train_years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024], help="Training years.")
    parser.add_argument("--test_years", type=int, nargs="+", default=[2025], help="Testing years.")
    parser.add_argument("--horizon", type=int, default=7, help="Forecast horizon in days (default: 7).")
    parser.add_argument("--growth", type=str, default="off", choices=["off", "linear"], help="NeuralProphet trend growth mode (default: 'off').")
    parser.add_argument("--np_epochs", type=int, default=60, help="NeuralProphet training epochs (default: 60).")
    parser.add_argument("--np_lr", type=float, default=0.05, help="NeuralProphet learning rate (default: 0.05).")
    parser.add_argument("--weekly", action="store_true", help="Enable weekly seasonality in NeuralProphet.")
    parser.add_argument("--var_mode", type=str, default="ridge_direct", choices=["ridge_direct", "ols_recursive"], help="Stage C residual VAR mode.")
    parser.add_argument("--var_lag", type=int, default=10, help="Lag window for ridge_direct VAR (default: 10).")
    parser.add_argument("--var_ic", type=str, default="aic", choices=["aic", "bic", "hqic", "fpe"], help="VAR lag criterion for diagnostics / ols_recursive.")
    parser.add_argument("--var_maxlags", type=int, default=14, help="Maximum VAR lag order for diagnostics.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output_dir", type=str, default="Hybrid_NP_VAR/output", help="Output directory.")
    parser.add_argument("--var_metrics", type=str, default="VAR/output_combined/metrics_summary.csv", help="Optional VAR metrics CSV.")
    parser.add_argument("--rnn_metrics", type=str, default="RNN/output/metrics_summary.csv", help="Optional RNN metrics CSV.")
    parser.add_argument("--seq2seq_metrics", type=str, default="Seq2Seq/output/metrics_summary.csv", help="Optional Seq2Seq metrics CSV.")
    return parser.parse_args()


def main():
    args = parse_arguments()
    data_path = resolve_data_path(args.data)
    df, exog_df = load_and_preprocess_data(
        data_path, date_col=args.date_col, features=args.features, exog_cols=args.exog_cols
    )

    run_hybrid_pipeline(
        df=df,
        exog_df=exog_df,
        train_years=tuple(args.train_years),
        test_years=tuple(args.test_years),
        horizon=args.horizon,
        growth=args.growth,
        np_epochs=args.np_epochs,
        np_lr=args.np_lr,
        weekly_seasonality=args.weekly,
        var_mode=args.var_mode,
        var_lag=args.var_lag,
        var_ic=args.var_ic,
        var_maxlags=args.var_maxlags,
        seed=args.seed,
        output_dir=Path(args.output_dir),
        var_metrics_path=Path(args.var_metrics) if args.var_metrics else None,
        rnn_metrics_path=Path(args.rnn_metrics) if args.rnn_metrics else None,
        seq2seq_metrics_path=Path(args.seq2seq_metrics) if args.seq2seq_metrics else None,
    )


if __name__ == "__main__":
    main()
