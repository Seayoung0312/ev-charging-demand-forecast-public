from __future__ import annotations

import numpy as np
import pandas as pd

from models.ml.base import ForecastModel


class SeasonalNaiveModel(ForecastModel):
    """Predict from a seasonal lag feature, defaulting to the previous day."""

    def __init__(self, params: dict):
        self.params = dict(params)
        self.pred_col = str(self.params.get("pred_col", "volume_lag_24"))

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        sample_weight: np.ndarray | None = None,
    ) -> "SeasonalNaiveModel":
        return self

    def predict(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        if self.pred_col not in df.columns:
            raise KeyError(f"seasonal_naive pred_col '{self.pred_col}' not found in data columns.")
        return df[self.pred_col].to_numpy(dtype=float)
