"""
Seq2Seq with Bahdanau Attention (Encoder-Decoder) Forecasting Pipeline.
Trains a multi-target, multi-horizon (1 to 7 days ahead) Encoder-Decoder GRU
with additive attention and known future seasonal encodings on daily meteorological data.

Default setup for combined_output.csv:
- Train: 2020-2024 (5 years, with chronological validation split for early stopping)
- Test:  2025 (1 out-of-sample year)
- Horizons: 1 to 7 days ahead (autoregressive decoder with attention)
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
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def setup_logger():
    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logging.getLogger("Seq2Seq_Attention")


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
        raise ValueError("No numeric features found for Seq2Seq modeling.")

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


def create_seq2seq_sequences(
    X_scaled: np.ndarray, y_scaled: np.ndarray, seasonal: np.ndarray, lookback: int, horizon: int
):
    """Creates (X_enc, dec_seasonal, y_target) sliding windows."""
    X_enc, dec_seas, y_tgt = [], [], []
    total = len(X_scaled)
    for i in range(lookback, total - horizon + 1):
        X_enc.append(X_scaled[i - lookback : i])
        dec_seas.append(seasonal[i : i + horizon])
        y_tgt.append(y_scaled[i : i + horizon])
    return (
        np.array(X_enc, dtype=np.float32),
        np.array(dec_seas, dtype=np.float32),
        np.array(y_tgt, dtype=np.float32),
    )


def compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    mae = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    denom = np.abs(actual)
    mask = denom > 1e-4
    mape = float(np.mean(np.abs((actual[mask] - predicted[mask]) / denom[mask])) * 100) if np.sum(mask) > 0 else np.nan
    r2 = float(r2_score(actual, predicted))
    return {"MAE": mae, "RMSE": rmse, "MAPE(%)": mape, "R2": r2}


class BahdanauAttention(nn.Module):
    """Additive attention over encoder time steps."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.W_enc = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W_dec = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.v = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, dec_hidden: torch.Tensor, enc_outputs: torch.Tensor):
        # dec_hidden: (batch, hidden_dim), enc_outputs: (batch, lookback, hidden_dim)
        energy = torch.tanh(self.W_enc(enc_outputs) + self.W_dec(dec_hidden).unsqueeze(1))
        scores = self.v(energy).squeeze(-1)  # (batch, lookback)
        attn_weights = F.softmax(scores, dim=-1)  # (batch, lookback)
        context = torch.bmm(attn_weights.unsqueeze(1), enc_outputs).squeeze(1)  # (batch, hidden_dim)
        return context, attn_weights


class Seq2SeqAttention(nn.Module):
    """Encoder-Decoder GRU with Bahdanau Attention and future seasonal conditioning."""

    def __init__(
        self,
        enc_input_dim: int,
        n_targets: int,
        seasonal_dim: int = 2,
        hidden_dim: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.n_targets = n_targets
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.encoder = nn.GRU(
            input_size=enc_input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attention = BahdanauAttention(hidden_dim)
        self.decoder_cell = nn.GRU(
            input_size=n_targets + seasonal_dim + hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, hidden_dim // 2),
            nn.GELU(),
            nn.Linear(hidden_dim // 2, n_targets),
        )

    def forward(
        self,
        enc_x: torch.Tensor,
        dec_seasonal: torch.Tensor,
        targets: torch.Tensor = None,
        teacher_forcing_ratio: float = 0.0,
    ):
        batch_size = enc_x.size(0)
        horizon = dec_seasonal.size(1)

        enc_outputs, hidden = self.encoder(enc_x)  # enc_outputs: (B, L, H), hidden: (num_layers, B, H)
        dec_input_y = enc_x[:, -1, : self.n_targets]  # Start from last observed target day

        preds = []
        attn_list = []

        for t in range(horizon):
            top_hidden = hidden[-1]  # (B, H)
            context, attn_w = self.attention(top_hidden, enc_outputs)
            attn_list.append(attn_w)

            step_in = torch.cat([dec_input_y, dec_seasonal[:, t, :], context], dim=-1).unsqueeze(1)
            dec_out, hidden = self.decoder_cell(step_in, hidden)  # dec_out: (B, 1, H)
            dec_out_sq = dec_out.squeeze(1)

            step_pred = self.out_proj(torch.cat([dec_out_sq, context], dim=-1))  # (B, n_targets)
            preds.append(step_pred)

            if targets is not None and teacher_forcing_ratio > 0.0 and torch.rand(1).item() < teacher_forcing_ratio:
                dec_input_y = targets[:, t, :]
            else:
                dec_input_y = step_pred

        preds_tensor = torch.stack(preds, dim=1)  # (B, horizon, n_targets)
        attn_tensor = torch.stack(attn_list, dim=1)  # (B, horizon, lookback)
        return preds_tensor, attn_tensor


def train_seq2seq(
    X_tr,
    seas_tr,
    y_tr,
    X_val,
    seas_val,
    y_val,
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
    model = Seq2SeqAttention(
        enc_input_dim=X_tr.shape[-1],
        n_targets=n_targets,
        seasonal_dim=seas_tr.shape[-1],
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
    ).to(device)

    train_loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(seas_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
    )
    X_val_t = torch.from_numpy(X_val).to(device)
    seas_val_t = torch.from_numpy(seas_val).to(device)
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
        tf_ratio = max(0.0, 0.5 * (1.0 - epoch / max(1, epochs // 2)))
        batch_losses = []
        for xb, sb, yb in train_loader:
            xb, sb, yb = xb.to(device), sb.to(device), yb.to(device)
            optimizer.zero_grad()
            preds, _ = model(xb, sb, targets=yb, teacher_forcing_ratio=tf_ratio)
            loss = criterion(preds, yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            batch_losses.append(loss.item())

        train_loss = float(np.mean(batch_losses))
        model.eval()
        with torch.no_grad():
            val_preds, _ = model(X_val_t, seas_val_t, targets=None, teacher_forcing_ratio=0.0)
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
                logger.info(f"[Seq2Seq+Attn] Early stopping at epoch {epoch} (best val_loss={best_val_loss:.5f})")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    return model, history


def run_seq2seq_pipeline(
    df: pd.DataFrame,
    train_years=None,
    test_years=None,
    lookback: int = 14,
    horizon: int = 7,
    hidden_dim: int = 128,
    num_layers: int = 2,
    dropout: float = 0.2,
    epochs: int = 80,
    batch_size: int = 32,
    lr: float = 1e-3,
    seed: int = 42,
    output_dir: Path = Path("Seq2Seq/output"),
    var_metrics_path: Path = None,
    rnn_metrics_path: Path = None,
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

    train_seasonal = add_seasonal_features(train_df)
    test_seasonal = add_seasonal_features(test_df)

    y_scaler = StandardScaler()
    y_train_scaled = y_scaler.fit_transform(train_df.values).astype(np.float32)
    y_test_scaled = y_scaler.transform(test_df.values).astype(np.float32)

    X_train_scaled = np.hstack([y_train_scaled, train_seasonal]).astype(np.float32)
    X_test_scaled = np.hstack([y_test_scaled, test_seasonal]).astype(np.float32)

    X_all_tr, seas_all_tr, y_all_tr = create_seq2seq_sequences(
        X_train_scaled, y_train_scaled, train_seasonal, lookback=lookback, horizon=horizon
    )
    val_split = int(len(X_all_tr) * 0.85)
    X_tr, seas_tr, y_tr = X_all_tr[:val_split], seas_all_tr[:val_split], y_all_tr[:val_split]
    X_val, seas_val, y_val = X_all_tr[val_split:], seas_all_tr[val_split:], y_all_tr[val_split:]
    logger.info(f"Training sequences: {len(X_tr)}, Validation sequences: {len(X_val)} (lookback={lookback}, horizon={horizon})")

    # Test sequences (multi-horizon 1..7 days)
    X_combined_test = np.vstack([X_train_scaled[-lookback:], X_test_scaled])
    y_combined_test = np.vstack([y_train_scaled[-lookback:], y_test_scaled])
    seas_combined_test = np.vstack([train_seasonal[-lookback:], test_seasonal])
    X_test_seq, seas_test_seq, _ = create_seq2seq_sequences(
        X_combined_test, y_combined_test, seas_combined_test, lookback=lookback, horizon=horizon
    )
    n_eval_windows = len(X_test_seq)

    # Full 1-day-ahead inputs for all len(test_df) days
    X_test_1d = np.array([X_combined_test[i : i + lookback] for i in range(len(test_df))], dtype=np.float32)
    seas_test_1d = np.array([test_seasonal[i : i + 1] for i in range(len(test_df))], dtype=np.float32)

    logger.info(f"\n==> Training Seq2Seq with Bahdanau Attention (hidden={hidden_dim}, layers={num_layers})...")
    model, history = train_seq2seq(
        X_tr, seas_tr, y_tr,
        X_val, seas_val, y_val,
        n_targets=n_targets,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        dropout=dropout,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        device=device,
    )

    with torch.no_grad():
        pred_multi_scaled, attn_weights = model(
            torch.from_numpy(X_test_seq).to(device),
            torch.from_numpy(seas_test_seq).to(device),
        )
        pred_multi_scaled = pred_multi_scaled.cpu().numpy()
        mean_attn = attn_weights.cpu().numpy().mean(axis=0)  # (horizon, lookback)

        pred_1d_scaled, _ = model(
            torch.from_numpy(X_test_1d).to(device),
            torch.from_numpy(seas_test_1d).to(device),
        )
        pred_1d_scaled = pred_1d_scaled.cpu().numpy()[:, 0, :]

    pred_multi = y_scaler.inverse_transform(pred_multi_scaled.reshape(-1, n_targets)).reshape(
        n_eval_windows, horizon, n_targets
    )
    pred_multi = clip_physical_bounds(pred_multi, cols)

    pred_1d = y_scaler.inverse_transform(pred_1d_scaled)
    pred_1d = clip_physical_bounds(pred_1d, cols)

    pred_1d_df = pd.DataFrame(pred_1d, index=test_df.index, columns=cols)
    pred_7d_first_df = pd.DataFrame(pred_multi[0], index=test_df.index[:horizon], columns=cols)

    horizon_records = []
    summary_records = []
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
            horizon_records.append({
                "Model": "Seq2Seq_Attention",
                "Variable": col,
                "Horizon_Day": h + 1,
                "MAE": mh["MAE"],
                "RMSE": mh["RMSE"],
                "MAPE(%)": mh["MAPE(%)"],
                "R2": mh["R2"],
            })

        summary_records.append({
            "Model": "Seq2Seq_Attention",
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
    horizon_df = pd.DataFrame(horizon_records)
    summary_df.to_csv(output_dir / "metrics_summary.csv", index=False)
    horizon_df.to_csv(output_dir / "horizon_metrics.csv", index=False)

    comp_1d = pd.DataFrame({"Date": test_df.index})
    for col in cols:
        comp_1d[f"{col}_actual"] = test_df[col].values
        comp_1d[f"{col}_seq2seq_1day"] = pred_1d_df[col].values
    comp_1d.to_csv(output_dir / "forecast_test_1day.csv", index=False)

    comp_7d = pd.DataFrame({"Date": test_df.index[:horizon]})
    for col in cols:
        comp_7d[f"{col}_actual"] = test_df[col].values[:horizon]
        comp_7d[f"{col}_seq2seq_7day"] = pred_7d_first_df[col].values
    comp_7d.to_csv(output_dir / f"forecast_{horizon}day_first_week.csv", index=False)

    logger.info("\n================ SEQ2SEQ + ATTENTION EVALUATION SUMMARY ================")
    display_cols = [
        "Variable", "1Day_Full_MAE", "1Day_Full_R2",
        f"Mean_1to{horizon}D_MAE", f"Mean_1to{horizon}D_R2",
        f"Day{horizon}_MAE", f"Day{horizon}_R2",
    ]
    print(summary_df[display_cols].to_string(index=False))

    # Build cross-model comparison table if VAR / RNN metrics exist
    comp_rows = []
    var_df = pd.read_csv(var_metrics_path) if var_metrics_path and Path(var_metrics_path).exists() else None
    rnn_df = pd.read_csv(rnn_metrics_path) if rnn_metrics_path and Path(rnn_metrics_path).exists() else None
    for _, srow in summary_df.iterrows():
        col = srow["Variable"]
        row = {
            "Variable": col,
            "Seq2Seq_1Day_MAE": srow["1Day_Full_MAE"],
            "Seq2Seq_1Day_R2": srow["1Day_Full_R2"],
            f"Seq2Seq_{horizon}DMean_MAE": srow[f"Mean_1to{horizon}D_MAE"],
            f"Seq2Seq_{horizon}DMean_R2": srow[f"Mean_1to{horizon}D_R2"],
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
                    row[f"{m_name}_1Day_MAE"] = r.iloc[0]["1Day_Full_MAE"]
                    row[f"{m_name}_1Day_R2"] = r.iloc[0]["1Day_Full_R2"]
                    row[f"{m_name}_{horizon}DMean_MAE"] = r.iloc[0].get(f"Mean_1to{horizon}D_MAE", np.nan)
                    row[f"{m_name}_{horizon}DMean_R2"] = r.iloc[0].get(f"Mean_1to{horizon}D_R2", np.nan)
        comp_rows.append(row)
    pd.DataFrame(comp_rows).to_csv(output_dir / "seq2seq_vs_var_rnn_comparison.csv", index=False)

    # Plots
    _generate_plots(cols, test_df, pred_1d_df, pred_7d_first_df, horizon_df, mean_attn, history, lookback, horizon, plots_dir)
    logger.info(f"All Seq2Seq+Attention results saved to: {output_dir.resolve()}")
    return summary_df, horizon_df


def _generate_plots(
    cols, test_df, pred_1d_df, pred_7d_first_df, horizon_df, mean_attn, history, lookback, horizon, plots_dir: Path
):
    n_cols = len(cols)
    n_rows = int(np.ceil(n_cols / 2))
    test_yr = str(test_df.index.year.min())

    # 1. 1-Day Full Year Plot
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows), dpi=200)
    axes = np.array(axes).flatten()
    for idx, c in enumerate(cols):
        ax = axes[idx]
        ax.plot(test_df.index, test_df[c], label=f"Actual ({test_yr})", color="#1f77b4", linewidth=1.4)
        ax.plot(test_df.index, pred_1d_df[c], label="Seq2Seq+Attention (1-Day)", color="#9467bd", linestyle="--", linewidth=1.2)
        ax.set_title(f"{c} — Seq2Seq+Attention 1-Day ({test_yr})", fontsize=11, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)
    for j in range(n_cols, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    fig.savefig(plots_dir / "seq2seq_1day_test.png")
    plt.close(fig)

    # 2. First 7-Day Forecast
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.8 * n_rows), dpi=200)
    axes = np.array(axes).flatten()
    for idx, c in enumerate(cols):
        ax = axes[idx]
        ax.plot(test_df.index[:horizon], test_df[c].iloc[:horizon], label=f"Actual ({horizon}D)", color="#1f77b4", marker="o", linewidth=2.0)
        ax.plot(test_df.index[:horizon], pred_7d_first_df[c], label=f"Seq2Seq+Attn (1–{horizon}D)", color="#9467bd", marker="s", linestyle="--", linewidth=1.6)
        ax.set_title(f"{c} — First {horizon}-Day Forecast", fontsize=11, fontweight="bold")
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %d"))
        ax.xaxis.set_major_locator(mdates.DayLocator())
        plt.setp(ax.get_xticklabels(), rotation=25, ha="right", fontsize=8.5)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.legend(loc="upper left", fontsize=8)
    for j in range(n_cols, len(axes)):
        fig.delaxes(axes[j])
    plt.tight_layout()
    fig.savefig(plots_dir / f"seq2seq_{horizon}day_first_week.png")
    plt.close(fig)

    # 3. Horizon R2 Plot
    fig, axes = plt.subplots(n_rows, 2, figsize=(16, 3.6 * n_rows), dpi=200)
    axes = np.array(axes).flatten()
    for idx, c in enumerate(cols):
        ax = axes[idx]
        sub = horizon_df[horizon_df["Variable"] == c]
        ax.plot(sub["Horizon_Day"], sub["R2"], marker="o", color="#9467bd", linewidth=1.8, label="Seq2Seq+Attention")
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

    # 4. Mean Attention Heatmap
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=200)
    im = ax.imshow(mean_attn, aspect="auto", cmap="viridis")
    fig.colorbar(im, ax=ax, label="Mean Attention Weight")
    ax.set_xticks(range(lookback))
    ax.set_xticklabels([f"t-{lookback - k}" for k in range(lookback)], fontsize=8)
    ax.set_yticks(range(horizon))
    ax.set_yticklabels([f"Day +{h + 1}" for h in range(horizon)], fontsize=9)
    ax.set_xlabel("Encoder Lookback Step")
    ax.set_ylabel("Decoder Forecast Horizon")
    ax.set_title("Mean Bahdanau Attention Weights (Test Year)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    fig.savefig(plots_dir / "attention_weights_heatmap.png")
    plt.close(fig)

    # 5. Training Loss Curve
    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=200)
    ax.plot(history["train_loss"], label="Train Huber Loss", color="#1f77b4", linewidth=1.6)
    ax.plot(history["val_loss"], label="Val Huber Loss", color="#d62728", linestyle="--", linewidth=1.6)
    ax.set_title("Seq2Seq + Attention Training Curve", fontsize=11, fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right")
    plt.tight_layout()
    fig.savefig(plots_dir / "training_loss_curve.png")
    plt.close(fig)


def parse_arguments():
    parser = argparse.ArgumentParser(description="Seq2Seq with Attention (Encoder-Decoder) Forecasting Pipeline.")
    parser.add_argument("--data", type=str, default="combined_output.csv", help="Path to CSV dataset.")
    parser.add_argument("--date_col", type=str, default="datum", help="Timestamp column name.")
    parser.add_argument("--features", type=str, nargs="+", default=None, help="Target feature columns.")
    parser.add_argument("--train_years", type=int, nargs="+", default=[2020, 2021, 2022, 2023, 2024], help="Training years.")
    parser.add_argument("--test_years", type=int, nargs="+", default=[2025], help="Testing years.")
    parser.add_argument("--lookback", type=int, default=14, help="Encoder sequence length in days (default: 14).")
    parser.add_argument("--horizon", type=int, default=7, help="Decoder forecast horizon in days (default: 7).")
    parser.add_argument("--hidden_dim", type=int, default=128, help="Encoder/Decoder hidden dimension (default: 128).")
    parser.add_argument("--num_layers", type=int, default=2, help="Number of stacked GRU layers (default: 2).")
    parser.add_argument("--dropout", type=float, default=0.2, help="Dropout rate (default: 0.2).")
    parser.add_argument("--epochs", type=int, default=80, help="Max training epochs (default: 80).")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size (default: 32).")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 1e-3).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--output_dir", type=str, default="Seq2Seq/output", help="Output directory.")
    parser.add_argument("--var_metrics", type=str, default="VAR/output_combined/metrics_summary.csv", help="Optional VAR metrics CSV.")
    parser.add_argument("--rnn_metrics", type=str, default="RNN/output/metrics_summary.csv", help="Optional RNN metrics CSV.")
    return parser.parse_args()


def main():
    args = parse_arguments()
    data_path = resolve_data_path(args.data)
    df = load_and_preprocess_data(data_path, date_col=args.date_col, features=args.features)

    run_seq2seq_pipeline(
        df=df,
        train_years=tuple(args.train_years),
        test_years=tuple(args.test_years),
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
        rnn_metrics_path=Path(args.rnn_metrics) if args.rnn_metrics else None,
    )


if __name__ == "__main__":
    main()
