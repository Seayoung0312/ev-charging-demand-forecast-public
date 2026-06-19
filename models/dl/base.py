from __future__ import annotations 

from abc import ABC, abstractmethod 

import numpy as np
import pandas as pd 

class SequenceForecastModel(ABC):
    """Base interface for sequence-family models."""

    @abstractmethod 
    def fit_fold(self, train_df: pd.DataFrame, valid_df: pd.DataFrame, *, cfg: dict, params: dict) -> None: 
        """Train one CV fold."""
    
    @abstractmethod 
    def predict_fold(self, valid_df: pd.DataFrame, *, cfg: dict) -> np.ndarray: 
        """Predict one CV fold."""

