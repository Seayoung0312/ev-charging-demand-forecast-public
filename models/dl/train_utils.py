"""Shared training utilities for DL sequence models."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

from models.dl.base import SequenceForecastModel


# ---------------------------------------------------------------------------
# Early Stopping
# ---------------------------------------------------------------------------

class EarlyStopping:
    """Patience-based early stopping on validation loss."""

    def __init__(self, patience: int = 50, delta: float = 0.0):
        self.patience = patience
        self.delta = delta
        self.counter = 0
        self.best_score: float | None = None
        self.early_stop = False
        self.improved = False

    def __call__(self, val_loss: float) -> None:
        score = -val_loss
        self.improved = False
        if self.best_score is None:
            self.best_score = score
            self.improved = True
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.improved = True
            self.counter = 0


# ---------------------------------------------------------------------------
# LR Scheduler
# ---------------------------------------------------------------------------

def adjust_learning_rate(optimizer: torch.optim.Optimizer, epoch: int, base_lr: float, lradj: str = "type1") -> None:
    """
    Adjust learning rate following code-transformer conventions.
    - type1: halve LR every epoch
    - type2: manual step schedule
    """
    if lradj == "type1":
        new_lr = base_lr * (0.5 ** (epoch - 1))
    elif lradj == "type2":
        schedule = {2: 5e-5, 4: 1e-5, 6: 5e-6, 8: 1e-6, 10: 5e-7, 15: 1e-7, 20: 5e-8}
        if epoch not in schedule:
            return
        new_lr = schedule[epoch]
    else:
        return

    for param_group in optimizer.param_groups:
        param_group["lr"] = new_lr


# ---------------------------------------------------------------------------
# Time features
# ---------------------------------------------------------------------------

def time_features_hourly(dt: pd.DatetimeIndex) -> np.ndarray:
    """Hourly time features in [-0.5, 0.5] (GluonTS style)."""
    hour = dt.hour.astype(np.float32) / 23.0 - 0.5
    dow = dt.dayofweek.astype(np.float32) / 6.0 - 0.5
    dom = (dt.day.astype(np.float32) - 1.0) / 30.0 - 0.5
    doy = (dt.dayofyear.astype(np.float32) - 1.0) / 365.0 - 0.5
    return np.stack([hour, dow, dom, doy], axis=-1)  # [T, 4]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class TimeSeriesDataset(Dataset):
    """
    Sliding-window dataset for multivariate time series.

    __getitem__ returns:
      seq_x:      [seq_len, N]
      seq_y:      [label_len + pred_len, N]
      seq_x_mark: [seq_len, d_mark]
      seq_y_mark: [label_len + pred_len, d_mark]
    """

    def __init__(
        self,
        data_x: np.ndarray,
        data_y: np.ndarray,
        data_stamp: np.ndarray,
        seq_len: int,
        label_len: int,
        pred_len: int,
    ):
        self.data_x = data_x
        self.data_y = data_y
        self.data_stamp = data_stamp
        self.seq_len = seq_len
        self.label_len = label_len
        self.pred_len = pred_len

    def __len__(self) -> int:
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def __getitem__(self, index: int):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        return seq_x, seq_y, seq_x_mark, seq_y_mark


# ---------------------------------------------------------------------------
# Base wrapper with shared data handling
# ---------------------------------------------------------------------------

class BaseSequenceWrapper(SequenceForecastModel):
    """
    Shared data handling for code-transformer style multivariate models.
    Subclasses override _build_model() and _model_name for specific architectures.
    """

    def __init__(self, params: dict[str, Any]):
        self.params = dict(params)
        self.model: nn.Module | None = None
        self.device = torch.device(self.params.get("device", "cpu"))
        self.scaler: StandardScaler | None = None
        self.zone_columns: list[str] = []
        self._full_data_scaled: np.ndarray | None = None
        self._full_stamp: np.ndarray | None = None
        self._full_time_index: pd.DatetimeIndex | None = None

    @property
    def _model_name(self) -> str:
        return "BaseModel"

    def _build_model(self, params: dict, enc_in: int) -> nn.Module:
        raise NotImplementedError

    def _pivot_to_wide(self, df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[str]]:
        """Long format → wide format pivot (index=time, columns=zones)."""
        time_col = cfg["time_col"]
        zone_col = cfg["zone_col"]
        target_col = cfg["target_col"]

        subset = df[[time_col, zone_col, target_col]].copy()
        subset[time_col] = pd.to_datetime(subset[time_col])
        pivot = subset.pivot_table(index=time_col, columns=zone_col, values=target_col)
        pivot = pivot.sort_index().ffill().bfill().fillna(0)
        zone_cols = [str(c) for c in pivot.columns.tolist()]
        pivot.columns = zone_cols
        return pivot, zone_cols

    def _make_time_stamp(self, time_index: pd.DatetimeIndex) -> np.ndarray:
        return time_features_hourly(time_index)

    def fit_fold(
        self,
        train_df: pd.DataFrame,
        valid_df: pd.DataFrame,
        *,
        cfg: dict,
        params: dict,
        trial: Any | None = None,
        verbose: bool = True,
    ) -> None:
        seq_len = int(params["seq_len"])
        label_len = int(params.get("label_len", seq_len))
        pred_len = int(params["pred_len"])

        # 1) Long -> Wide pivot
        combined_df = pd.concat([train_df, valid_df], ignore_index=True)
        pivot, zone_cols = self._pivot_to_wide(combined_df, cfg)
        self.zone_columns = zone_cols

        # 2) Train/valid time split
        time_col = cfg["time_col"]
        train_max_time = pd.to_datetime(train_df[time_col]).max()
        border2 = int(pivot.index.searchsorted(train_max_time, side="right"))

        data_raw = pivot.values.astype(np.float32)

        # 3) StandardScaler
        self.scaler = StandardScaler()
        if params.get("scale", True):
            self.scaler.fit(data_raw[:border2])
            data_scaled = self.scaler.transform(data_raw).astype(np.float32)
        else:
            data_scaled = data_raw

        # 4) Time features
        stamp = self._make_time_stamp(pivot.index).astype(np.float32)

        self._full_data_scaled = data_scaled
        self._full_stamp = stamp
        self._full_time_index = pivot.index

        # 5) Datasets
        train_dataset = TimeSeriesDataset(
            data_scaled[:border2], data_scaled[:border2], stamp[:border2],
            seq_len, label_len, pred_len,
        )
        valid_dataset = TimeSeriesDataset(
            data_scaled[border2:], data_scaled[border2:], stamp[border2:],
            seq_len, label_len, pred_len,
        )

        if len(train_dataset) == 0:
            raise ValueError(
                f"No training samples: border2={border2}, seq_len={seq_len}, pred_len={pred_len}."
            )

        # 6) Build model
        enc_in = len(zone_cols)
        self.model = self._build_model(params, enc_in).to(self.device)

        # 7) Training loop
        batch_size = int(params.get("batch_size", 32))
        epochs = int(params.get("epochs", 10))
        lr = float(params.get("lr", 1e-4))
        weight_decay = float(params.get("weight_decay", 0.0))
        patience = int(params.get("patience", 50))

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        loss_fn = nn.MSELoss()

        early_stopping = EarlyStopping(patience=patience)
        best_state_dict = None

        for epoch in range(epochs):
            # Train
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0
            for seq_x, seq_y, seq_x_mark, seq_y_mark in train_loader:
                seq_x = seq_x.float().to(self.device)
                seq_y = seq_y.float().to(self.device)
                seq_x_mark = seq_x_mark.float().to(self.device)

                outputs = self.model(seq_x, seq_x_mark)
                target = seq_y[:, -pred_len:, :]
                loss = loss_fn(outputs, target)

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()
                n_batches += 1

            avg_train_loss = epoch_loss / max(n_batches, 1)

            # Validate
            val_loss = self._evaluate(valid_dataset, batch_size, pred_len, loss_fn) if len(valid_dataset) > 0 else avg_train_loss

            if verbose:
                print(
                    f"  [{self._model_name}] Epoch {epoch+1}/{epochs} - "
                    f"train_loss: {avg_train_loss:.6f}, val_loss: {val_loss:.6f}, "
                    f"lr: {optimizer.param_groups[0]['lr']:.2e}"
                )

            # Optuna: report validation loss per epoch for pruning
            if trial is not None:
                import optuna

                trial.report(val_loss, step=epoch)
                if trial.should_prune():
                    raise optuna.TrialPruned()

            # Early Stopping
            early_stopping(val_loss)
            if early_stopping.improved:
                best_state_dict = {k: v.clone() for k, v in self.model.state_dict().items()}
            if early_stopping.early_stop:
                if verbose:
                    print(f"  [{self._model_name}] Early stopping at epoch {epoch+1}")
                break

            # LR Scheduler
            adjust_learning_rate(optimizer, epoch + 1, lr, params.get("lradj", "type1"))

        if best_state_dict is not None:
            self.model.load_state_dict(best_state_dict)

    def _evaluate(self, dataset: TimeSeriesDataset, batch_size: int, pred_len: int, loss_fn: nn.Module) -> float:
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        self.model.eval()
        total_loss = 0.0
        n_batches = 0
        with torch.no_grad():
            for seq_x, seq_y, seq_x_mark, seq_y_mark in loader:
                seq_x = seq_x.float().to(self.device)
                seq_y = seq_y.float().to(self.device)
                seq_x_mark = seq_x_mark.float().to(self.device)
                outputs = self.model(seq_x, seq_x_mark)
                target = seq_y[:, -pred_len:, :]
                total_loss += loss_fn(outputs, target).item()
                n_batches += 1
        return total_loss / max(n_batches, 1)

    def predict_fold(self, df: pd.DataFrame, *, cfg: dict) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit_fold() first.")

        seq_len = int(self.params["seq_len"])
        pred_len = int(self.params["pred_len"])
        time_col = cfg["time_col"]
        zone_col = cfg["zone_col"]

        data_scaled = self._full_data_scaled
        stamp = self._full_stamp
        time_index = self._full_time_index
        n_times = len(data_scaled)

        # Run model on all valid sliding windows
        self.model.eval()
        pred_matrix = np.full((n_times, len(self.zone_columns)), np.nan, dtype=np.float32)
        batch_size = int(self.params.get("batch_size", 32))
        valid_starts = list(range(n_times - seq_len - pred_len + 1))

        if valid_starts:
            with torch.no_grad():
                for batch_start in range(0, len(valid_starts), batch_size):
                    batch_indices = valid_starts[batch_start:batch_start + batch_size]
                    bx_list = []
                    bx_mark_list = []
                    for idx in batch_indices:
                        bx_list.append(data_scaled[idx:idx + seq_len])
                        bx_mark_list.append(stamp[idx:idx + seq_len])

                    bx = torch.tensor(np.stack(bx_list), dtype=torch.float32).to(self.device)
                    bx_mark = torch.tensor(np.stack(bx_mark_list), dtype=torch.float32).to(self.device)
                    outputs = self.model(bx, bx_mark)  # [B, pred_len, N_zones]
                    outputs_np = outputs.cpu().numpy()

                    # Inverse scale
                    if self.scaler is not None and self.params.get("scale", True):
                        for b_idx in range(outputs_np.shape[0]):
                            for p in range(pred_len):
                                outputs_np[b_idx, p, :] = self.scaler.inverse_transform(
                                    outputs_np[b_idx, p, :].reshape(1, -1)
                                ).flatten()

                    for b_idx, idx in enumerate(batch_indices):
                        for p in range(pred_len):
                            target_time_idx = idx + seq_len + p
                            if target_time_idx < n_times:
                                pred_matrix[target_time_idx, :] = outputs_np[b_idx, p, :]

        # Map to long-format row order using y_time
        time_to_idx = {t: i for i, t in enumerate(time_index)}
        zone_to_idx = {z: i for i, z in enumerate(self.zone_columns)}

        predictions = np.full(len(df), np.nan, dtype=np.float32)
        for i, (_, row) in enumerate(df.iterrows()):
            y_time = pd.Timestamp(row["y_time"]) if "y_time" in row.index else pd.Timestamp(row[time_col])
            z = str(row[zone_col])
            t_idx = time_to_idx.get(y_time)
            z_idx = zone_to_idx.get(z)
            if t_idx is not None and z_idx is not None:
                val = pred_matrix[t_idx, z_idx]
                if not np.isnan(val):
                    predictions[i] = val

        fallback = float(df["y"].mean()) if "y" in df.columns else 0.0
        nan_mask = np.isnan(predictions)
        if nan_mask.any():
            predictions[nan_mask] = fallback

        return predictions
