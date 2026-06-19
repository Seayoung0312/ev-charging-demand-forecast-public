from __future__ import annotations 

import numpy as np 
import pandas as pd 

from models.dl.base import SequenceForecastModel 


class DummySequenceModel(SequenceForecastModel): 
    """Smoke-test sequence model that predicts using an existing feature column."""
    def __init__(self, params: dict):
        self.params = dict(params) 
        self.pred_col = str(self.params.get("pred_col", "volume_lag_1"))
    
    def fit_fold(self, train_df: pd.DataFrame, valid_df: pd.DataFrame, *, cfg: dict, params: dict) -> None: 
        """No-op training; only resolve which feature column to use for prediction."""
        self.pred_col = str(params.get("pred_col", self.pred_col))
    
    def predict_fold(self, valid_df: pd.DataFrame, *, cfg: dict) -> np.ndarray:
        """Return predictions from the configured feature column."""
        if self.pred_col not in valid_df.columns:
            raise KeyError(f"dummy sequence pred_col '{self.pred_col}' not found.")
        return valid_df[self.pred_col].to_numpy(dtype=float)