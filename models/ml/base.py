from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
import pandas as pd


class ForecastModel(ABC):
    """Base interface for all tabular forecasting models."""

    @abstractmethod
    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        sample_weight: np.ndarray | None = None,
    ) -> "ForecastModel":
        """Train model on one fold."""

    @abstractmethod
    def predict(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        """Predict on one fold."""

    @property
    def supports_tuning(self) -> bool:
        """Whether this model supports hyperparameter tuning."""
        return True
