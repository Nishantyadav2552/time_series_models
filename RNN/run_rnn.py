"""
Multi-Target LSTM and GRU (Recurrent Neural Network) Forecasting Pipeline.
Trains multi-target, multi-horizon (1 to 7 days ahead) LSTM and GRU models
on daily meteorological time series (e.g., combined_output.csv).

Default setup for combined_output.csv:
- Train: 2020-2024 (5 years, with chronological validation split for early stopping)
- Test:  2025 (1 out-of-sample year)
- Horizons: 1 to 7 days ahead (direct multi-horizon output)
"""

import os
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
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("RNN_Forecast")


logger = setup_logger()


def set_seed(seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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
    file_path: Path, date_col: str = None, freq: str = "D", features: list = None
) -> pd.DataFrame:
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
        raise ValueError("No numeric features found for RNN modeling.")

    try:
        numeric_df = numeric_df.asfreq(freq)
    except Exception as e:
        logger.debug(f"Frequency enforcement info: {e}")

    null_counts = numeric_df.isnull().sum()
    if null_counts.any():
        logger.warning(f"Found missing values:\n{null_counts[null_counts > 0]}. Imputing via time interpolation.")
        numeric_df = numeric_df.interpolate(method="time").bfill().ffill()

    logger.info(f"Loaded {numeric_df.shape[0]} observations across {numeric_df.shape[1]} target variables.")
    logger.info(f"Variables: {list(numeric_df.columns)}")
    logger.info(f"Date range: {numeric_df.index.min().date()} to {numeric_df.index.max().date()}")
    return numeric_df


def split_by_years(df: pd.DataFrame, train_years=None, test_years=None):
    data_years = sorted(list(df.index.year.unique()))
    if train_years is None and test_years is None:
        test_years = [data_years[-1]]
        train_years = data_years[:-1]

    train_df = df[df.index.year.isin(train_years)].copy()
    test_df = df[df.index.year.isin(test_years)].copy()
    logger.info(f"Split -> Train={sorted(train_years)} ({len(train_df)} rows), Test={sorted(test_years)} ({len(test_df)} rows)")
    return train_df, test_df


def add_seasonal_features(df: pd.DataFrame) -> np.ndarray:
    """Returns 2-column array of yearly cyclical sin/cos encodings."""
    doy = df.index.dayofyear.values.astype(np.float32)
    angle = 2.0 * np.pi * doy / 365.25
    return np.column_stack([np.sin(angle), np.cos(angle)]).astype(np.float32)


def clip_physical_bounds(arr: np.ndarray, cols: list) -> np.ndarray:
    """Clamps predicted values to physically valid bounds per variable."""
    out = arr.copy()
    for idx, col in enumerate(cols):
        low_col = col.lower()
        if "relative_humidity" in low_col:
            out[..., idx] = np.clip(out[..., idx], 0.0, 100.0)
        elif any(k in low_col for k in ("snowfall", "snow_depth", "total_precipitation", "solar_radiation")):
            out[..., idx] = np.clip(out[..., idx], 0.0, None)
    return out


def create_sequences(X_scaled: np.ndarray, y_scaled: np.ndarray, lookback: int, horizon: int):
    """Creates sliding-window (X_seq, y_seq) pairs for direct multi-horizon forecasting."""
    X_list, y_list = [], []
    total = len(X_scaled)
    for i in range(lookback, total - horizon + 1):
        X_list.append(X_scaled[i - lookback : i])
        y_list.append(y_scaled[i : i + horizon])
    return np.array(X_list, dtype=np.float32), np.array(y_list, dtype=np.float32)


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    denom = np.abs(actual)
    mask = denom > 1e-4
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / denom[mask])) * 100) if np.sum(mask) > 0 else np.nan
    r2 = float(r2_score(actual, predicted))
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "R2": r2}


class MultiTargetRNN(nn.Module):
    """Multi-target, multi-horizon Recurrent Neural Network (LSTM or GRU)."""

    def __init__(
        self,
        rnn_type: str,
        input_dim: int,
        hidden_dim: int,
        num_layers: int,
        horizon: int,
        n_targets: int,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.rnn_type = rnn_type.upper()
        self.horizon = horizon
        self.n_targets = n_targets

        rnn_cls = nn.LSTM if self.rnn_type == "LSTM" else nn.GRU
        self.rnn = rnn_cls(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, horizon * n_targets),
        )

    def forward(self, x):
        out, _ = self.rnn(x)
        last_hidden = out[:, -1, :]
        pred = self.head(last_hidden)
        return pred.view(-1, self.horizon, self.n_targets)


def train_rnn_model(
    rnn_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    horizon: int,
    n_targets: int,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1e-3,
    patience: int = 12,
    device: torch.device = torch.device("cpu"),
):
    model = MultiTargetRNN(
        rnn_type=rnn_type,
        input_dim=X_train.shape[-1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        horizon=horizon,
        n_targets=n_targets,
        dropout=dropout,
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_val).to(device)
    y_val_t = torch.from_numpy(y_val).to(device)

    criterion = nn.HuberLoss(delta=1.0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=5)

    best_val_loss = float("inf")
    best_state = None
    wait = 0
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(1, epochs + 1):
        model.train()
        batch_losses = []
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses))
        model.eval()
        with torch.no_grad():
            val_preds = model(X_val_t)
            val_loss = float(criterion(val_preds, y_val_t).item())

        scheduler.step(val_loss)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                logger.info(f"[{rnn_type}] Early stopping at epoch {epoch} (best val_loss={best_val_loss:.5f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return model, history


def run_rnn_pipeline(
    df: pd.DataFrame,
    train_years=None,
    test_years=None,
    models_to_run=("LSTM", "GRU"),
    lookback: int = 14,
    horizon: int = 7,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    output_dir: Path = Path("RNN/output"),
    var_metrics_path: Path = None,
):
    set_seed(seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using PyTorch device: {device}")

    cols = list(df.columns)
    n_targets = len(cols)
    train_df, test_df = split_by_years(df, train_years=train_years, test_years=test_years)

    # Build feature matrices (targets + cyclical seasonal encodings)
    train_seasonal = add_seasonal_features(train_df)
    test_seasonal = add_seasonal_features(test_df)

    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(train_df.values).astype(np.float32)
    y_test_scaled = y_scaler.transform(test_df.values).astype(np.float32)

    X_train_scaled = np.hstack([y_train_scaled, train_seasonal]).astype(np.float32)
    X_test_scaled = np.hstack([y_test_scaled, test_seasonal]).astype(np.float32)

    # Chronological train/val split inside training years (85% train, 15% val)
    X_all_tr, y_all_tr = create_sequences(X_train_scaled, y_train_scaled, lookback=lookback, horizon=horizon)
    val_split = int(len(X_all_tr) * 0.85)
    X_tr, y_tr = X_all_tr[:val_split], y_all_tr[:val_split]
    X_val, y_val = X_all_tr[val_split:], y_all_tr[val_split:]
    logger.info(f"Training sequences: {len(X_tr)}, Validation sequences: {len(X_val)} (lookback={lookback}, horizon={horizon})")

    # Build test sequences using last `lookback` days of training as context for Jan 1..horizon
    X_combined_test = np.vstack([X_train_scaled[-lookback:], X_test_scaled])
    y_combined_test = np.vstack([y_train_scaled[-lookback:], y_test_scaled])
    X_test_seq, _ = create_sequences(X_combined_test, y_combined_test, lookback=lookback, horizon=horizon)
    # Note: X_test_seq[i] predicts test_df.iloc[i : i + horizon] for i = 0 .. len(test_df) - horizon
    n_eval_windows = len(X_test_seq)

    # Also build full 1-day ahead predictions for all len(test_df) days
    X_test_1d_list = [X_combined_test[i : i + lookback] for i in range(len(test_df))]
    X_test_1d = np.array(X_test_1d_list, dtype=np.float32)

    all_horizon_records = []
    summary_records = []
    histories = {}
    preds_1day_by_model = {}
    preds_7day_first_week = {}

    for rnn_type in models_to_run:
        logger.info(f"\n==> Training Multi-Target {rnn_type} (hidden={hidden_dim}, layers={num_layers})...")
        model, hist = train_rnn_model(
            rnn_type=rnn_type,
            X_train=X_tr,
            y_train=y_tr,
            X_val=X_val,
            y_val=y_val,
            horizon=horizon,
            n_targets=n_targets,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            device=device,
        )
        histories[rnn_type] = hist

        with torch.no_grad():
            # Multi-horizon predictions over test windows: (n_eval_windows, horizon, n_targets)
            pred_multi_scaled = model(torch.from_numpy(X_test_seq).to(device)).cpu().numpy()
            # Full-year 1-day-ahead predictions: (len(test_df), n_targets)
            pred_1d_scaled = model(torch.from_numpy(X_test_1d).to(device)).cpu().numpy()[:, 0, :]

        # Inverse transform to physical units and clip physical bounds
        pred_multi = y_scaler.inverse_transform(pred_multi_scaled.reshape(-1, n_targets)).reshape(
            n_eval_windows, horizon, n_targets
        )
        pred_multi = clip_physical_bounds(pred_multi, cols)

        pred_1d = y_scaler.inverse_transform(pred_1d_scaled)
        pred_1d = clip_physical_bounds(pred_1d, cols)

        preds_1day_by_model[rnn_type] = pd.DataFrame(pred_1d, index=test_df.index, columns=cols)
        preds_7day_first_week[rnn_type] = pd.DataFrame(
            pred_multi[0], index=test_df.index[:horizon], columns=cols
        )

        # Evaluate each variable across 1-day full year, first 7-day trajectory, and horizons 1..horizon
        for c_idx, col in enumerate(cols):
            m_1d = compute_metrics(test_df[col].values, pred_1d[:, c_idx])
            m_first7 = compute_metrics(test_df[col].values[:horizon], pred_multi[0, :, c_idx])

            h_maes, h_rmses, h_r2s = [], [], []
            for h in range(horizon):
                actual_h = test_df[col].values[h : h + n_eval_windows]
                pred_h = pred_multi[:, h, c_idx]
                mh = compute_metrics(actual_h, pred_h)
                h_maes.append(mh["MAE"])
                h_rmses.append(mh["RMSE"])
                h_r2s.append(mh["R2"])
                all_horizon_records.append({
                    "Model": rnn_type,
                    "Variable": col,
                    "Horizon_Day": h + 1,
                    "MAE": mh["MAE"],
                    "RMSE": mh["RMSE"],
                    "MAPE(%)": mh["MAPE(%)"],
                    "R2": mh["R2"],
                })

            summary_records.append({
                "Model": rnn_type,
                "Variable": col,
                "1Day_Full_MAE": m_1d["MAE"],
                "1Day_Full_RMSE": m_1d["RMSE"],
                "1Day_Full_MAPE(%)": m_1d["MAPE(%)"],
                "1Day_Full_R2": m_1d["R2"],
                f"First_{horizon}D_MAE": m_first7["MAE"],
                f"First_{horizon}D_RMSE": m_first7["RMSE"],
                f"First_{horizon}D_R2": m_first7["R2"],
                f"Mean_1to{horizon}D_MAE": float(np.mean(h_maes)),
                f"Mean_1to{horizon}D_RMSE": float(np.mean(h_rmses)),
                f"Mean_1to{horizon}D_R2": float(np.mean(h_r2s)),
                f"Day{horizon}_MAE": h_maes[-1],
                f"Day{horizon}_RMSE": h_rmses[-1],
                f"Day{horizon}_R2": h_r2s[-1],
            })

    summary_df = pd.DataFrame(summary_records)
    horizon_df = pd.DataFrame(all_horizon_records)
    summary_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    horizon_df.to_csv(output_dir / "horizon_metrics.csv", index=False)

    # Save 1-day full test comparison CSV
    comp_1d = pd.DataFrame({"Date": test_df.index})
    for col in cols:
        comp_1d[f"{col}_actual"] = test_df[col].values
        for rnn_type in models_to_run:
            comp_1d[f"{col}_{rnn_type}_1day"] = preds_1day_by_model[rnn_type][col].values
    comp_1d.to_csv(output_dir / "forecast_test_1day.csv", index=False)

    # Save first 7-day sample forecast CSV
    comp_7d = pd.DataFrame({"Date": test_df.index[:horizon]})
    for col in cols:
        comp_7d[f"{col}_actual"] = test_df[col].values[:horizon]
        for rnn_type in models_to_run:
            comp_7d[f"{col}_{rnn_type}_7day"] = preds_7day_first_week[rnn_type][col].values
    comp_7d.to_csv(output_dir / f"forecast_{horizon}day_first_week.csv", index=False)

    logger.info("\n================ MULTI-TARGET RNN EVALUATION SUMMARY ================")
    display_cols = [
        "Model", "Variable", "1Day_Full_MAE", "1Day_Full_R2",
        f"Mean_1to{horizon}D_MAE", f"Mean_1to{horizon}D_R2",
        f"Day{horizon}_MAE", f"Day{horizon}_R2",
    ]
    print(summary_df[display_cols].to_string(index=False))

    # Optional comparison against VAR 1-step & 7-day metrics
    if var_metrics_path and Path(var_metrics_path).exists():
        var_df = pd.read_csv(var_metrics_path)
        comp_rows = []
        for col in cols:
            v_row = var_df[var_df["Variable"] == col]
            if v_row.empty:
                continue
            v = v_row.iloc[0]
            row = {
                "Variable": col,
                "VAR_1Step_MAE": v.get("1Step_MAE", np.nan),
                "VAR_1Step_R2": v.get("1Step_R2", np.nan),
            }
            for rnn_type in models_to_run:
                r = summary_df[(summary_df["Model"] == rnn_type) & (summary_df["Variable"] == col)].iloc[0]
                row[f"{rnn_type}_1Day_MAE"] = r["1Day_Full_MAE"]
                row[f"{rnn_type}_1Day_R2"] = r["1Day_Full_R2"]
                row[f"{rnn_type}_7DMean_MAE"] = r[f"Mean_1to{horizon}D_MAE"]
                row[f"{rnn_type}_7DMean_R2"] = r[f"Mean_1to{horizon}D_R2"]
            comp_rows.append(row)
        if comp_rows:
            pd.DataFrame(comp_rows).to_csv(output_dir / "rnn_vs_var_comparison.csv", index=False)

    # Generate plots
    _generate_plots(
        cols=cols,
        test_df=test_df,
        models_to_run=models_to_run,
        preds_1day_by_model=preds_1day_by_model,
        preds_7day_first_week=preds_7day_first_week,
        horizon_df=horizon_df,
        histories=histories,
        horizon=horizon,
        plots_dir=plots_dir,
    )

    logger.info(f"All RNN results saved to: {output_dir.resolve()}")
    return summary_df, horizon_df


def _generate_plots(
    cols,
    test_df,
    models_to_run,
    preds_1day_by_model,
    preds_7day_first_week,
    horizon_df,
    histories,
    horizon,
    plots_dir: Path,
):
    colors = {"LSTM": "#d62728", "GRU": "#2ca02c"}
    n_cols = len(cols)
    n_rows = int(np.ceil(n_cols / 2))
    test_yr = str(test_df.index.year.min())

    # 1. Full Test Year 1-Day-Ahead Forecast vs Actual
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows), dpi=200)
    axes = np.array(axes).flatten()
    for idx, c in enumerate(cols):
        ax = axes[idx]
        ax.plot(test_df.index, test_df[c], label=f"Actual ({test_yr})", color="#1f77b4", linewidth=1.4, alpha=0.9)
        for m in models_to_run:
            ax.plot(
                test_df.index,
                preds_1day_by_model[m][c],
                label=f"{m} (1-Day)",
                color=colors.get(m, "#ff7f0e"),
                linestyle="--",
                linewidth=1.2,
                alpha=0.85,
            )
        ax.set_title(f"{c} — 1-Day Ahead ({test_yr})", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)
    for j in range(n_cols, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    fig.savefig(plots_dir / "lstm_vs_gru_1day_test.png")
    plt.close(fig)

    # 2. First 7-Day Multi-Horizon Forecast vs Actual
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows), dpi=200)
    axes = np.array(axes).flatten()
    for idx, c in enumerate(cols):
        ax = axes[idx]
        ax.plot(
            test_df.index[:horizon],
            test_df[c].iloc[:horizon],
            label=f"Actual ({horizon} Days)",
            color="#1f77b4",
            marker="o",
            linewidth=2.0,
        )
        for m in models_to_run:
            ax.plot(
                test_df.index[:horizon],
                preds_7day_first_week[m][c],
                label=f"{m} (1–{horizon}D Forecast)",
                color=colors.get(m, "#ff7f0e"),
                marker="s",
                linestyle="--",
                linewidth=1.6,
            )
        ax.set_title(f"{c} — First {horizon}-Day Forecast", fontsize=11, fontweight="bold")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.DayLocator())
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)
    for j in range(n_cols, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    fig.savefig(plots_dir / f"lstm_vs_gru_{horizon}day_first_week.png")
    plt.close(fig)

    # 3. Horizon Degradation (R2 across Day 1 to Day 7)
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.6 * n_rows), dpi=200)
    axes = np.array(axes).flatten()
    for idx, c in enumerate(cols):
        ax = axes[idx]
        sub = horizon_df[horizon_df["Variable"] == c]
        for m in models_to_run:
            msub = sub[sub["Model"] == m]
            ax.plot(msub["Horizon_Day"], msub["R2"], marker="o", label=m, color=colors.get(m, "#ff7f0e"), linewidth=1.8)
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

    # 4. Training / Validation Loss Curves
    fig, axes = plt.subplots(1, len(models_to_run), figsize=(7 * len(models_to_run), 4.5), dpi=200)
    if len(models_to_run) == 1:
        axes = [axes]
    for ax, m in zip(axes, models_to_run):
        ax.plot(histories[m]["train_loss"], label="Train Huber Loss", color="#1f77b4", linewidth=1.6)
        ax.plot(histories[m]["val_loss"], label="Val Huber Loss", color="#d62728", linestyle="--", linewidth=1.6)
        ax.set_title(f"Multi-Target {m} Training Curve", fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(plots_dir / "training_loss_curves.png")
    plt.close(fig)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Multi-Target LSTM / GRU Forecasting Pipeline.")
    parser.add_argument("--data", type=str, default="combined_output.csv", help="Path to CSV dataset.")
    parser.add_argument("--date_col", type=str, default="datum", help="Timestamp column name.")
    parser.add_argument("--features", type=str, nargs="+", default=None, help="Target feature columns.")
    parser.add_argument("--train_years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024], help="Training years.")
    parser.add_argument("--test_years", type=int, nargs="+", default=[2025], help="Testing years.")
    parser.add_argument("--model_type", type=str, default="both", choices=["lstm", "gru", "both"], help="Which RNN architecture to run.")
    parser.add_argument("--lookback", type=int, default=14, help="Input sequence length in days (default: 14).")
    parser.add_argument("--horizon", type=int, default=7, help="Multi-step forecast horizon in days (default: 7).")
    parser.add_argument("--hidden_dim", type=int, default=128, help="RNN hidden dimension (default: 128).")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of stacked RNN layers (default: 2).")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate (default: 0.2).")
    parser.add_argument("--epochs", type=int, default=80, help="Max training epochs (default: 80).")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output_dir", type=str, default="RNN/output", help="Output directory.")
    parser.add_argument("--var_metrics", type=str, default="VAR/output_combined/metrics_summary.csv", help="Optional VAR metrics CSV for comparison.")
    return parser.parse_args()


def main():
    args = parse_arguments()
    data_path = resolve_data_path(args.data)
    df = load_and_preprocess_data(data_path, date_col=args.date_col, features=args.features)
    models = ("LSTM", "GRU") if args.model_type == "both" else (args.model_type.upper(),)

    run_rnn_pipeline(
        df=df,
        train_years=tuple(args.train_years),
        test_years=tuple(args.test_years),
        models_to_run=models,
        lookback=args.lookback,
        horizon=args.horizon,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        seed=args.seed,
        output_dir=Path(args.output_dir),
        var_metrics_path=Path(args.var_metrics) if args.var_metrics else None,
    )


if __name__ == "__main__":
    main()
