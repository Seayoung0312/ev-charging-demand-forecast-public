from __future__ import annotations

import numpy as np
import pandas as pd

from models.ml.base import ForecastModel


class MovingAvgModel(ForecastModel):
    def __init__(self, params: dict):
        self.params = dict(params)
        self.pred_col = str(self.params.get("pred_col", "volume_rollmean_24"))

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        sample_weight: np.ndarray | None = None,
    ) -> "MovingAvgModel":
        return self

    def predict(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        if self.pred_col not in df.columns:
            raise KeyError(
                f"moving_avg pred_col '{self.pred_col}' not found in data columns."
            )
        return df[self.pred_col].to_numpy()
