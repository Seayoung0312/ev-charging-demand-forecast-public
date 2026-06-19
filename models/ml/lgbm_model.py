from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from models.ml.base import ForecastModel


class LGBMModel(ForecastModel):
    def __init__(self, params: dict, zone_col: str):
        self.params = dict(params)
        self.zone_col = zone_col
        self.model: LGBMRegressor | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        sample_weight: np.ndarray | None = None,
    ) -> "LGBMModel":
        x_train = train_df[feature_cols].copy()
        y_train = train_df[target_col].values
        if self.zone_col in x_train.columns:
            x_train[self.zone_col] = x_train[self.zone_col].astype("category")

        self.model = LGBMRegressor(
            n_estimators=int(self.params.get("n_estimators", 700)),
            learning_rate=float(self.params.get("learning_rate", 0.03)),
            num_leaves=int(self.params.get("num_leaves", 63)),
            random_state=int(self.params.get("random_state", 42)),
            objective=str(self.params.get("objective", "regression")),
            n_jobs=int(self.params.get("n_jobs", -1)),
            min_child_samples=int(self.params.get("min_child_samples", 20)),
            subsample=float(self.params.get("subsample", 1.0)),
            colsample_bytree=float(self.params.get("colsample_bytree", 1.0)),
        )
        self.model.fit(x_train, y_train, sample_weight=sample_weight)
        return self

    def predict(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model is not trained.")
        x = df[feature_cols].copy()
        if self.zone_col in x.columns:
            x[self.zone_col] = x[self.zone_col].astype("category")
        return self.model.predict(x)
