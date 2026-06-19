from __future__ import annotations

import numpy as np
import pandas as pd

from models.ml.base import ForecastModel


class XGBModel(ForecastModel):
    """XGBoost regressor wrapper for long-format tabular features."""

    def __init__(self, params: dict, zone_col: str):
        self.params = dict(params)
        self.zone_col = zone_col
        self.model = None
        self.categorical_levels: dict[str, list[object]] = {}

    def _fit_features(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        x = df[feature_cols].copy()
        self.categorical_levels = {}
        for col in x.columns:
            if pd.api.types.is_object_dtype(x[col]) or isinstance(x[col].dtype, pd.CategoricalDtype):
                categories = pd.Series(x[col].dropna().unique()).sort_values().tolist()
                self.categorical_levels[col] = categories
                x[col] = pd.Categorical(x[col], categories=categories).codes
        return x.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=False)

    def _predict_features(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        x = df[feature_cols].copy()
        for col, categories in self.categorical_levels.items():
            if col in x.columns:
                x[col] = pd.Categorical(x[col], categories=categories).codes
        return x.apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float32, copy=False)

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        sample_weight: np.ndarray | None = None,
    ) -> "XGBModel":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError("XGBoost is required for model.name='xgb'. Install with: pip install xgboost") from exc

        x_train = self._fit_features(train_df, feature_cols)
        y_train = train_df[target_col].values
        self.model = XGBRegressor(
            n_estimators=int(self.params.get("n_estimators", 700)),
            learning_rate=float(self.params.get("learning_rate", 0.03)),
            max_depth=int(self.params.get("max_depth", 6)),
            min_child_weight=float(self.params.get("min_child_weight", 1.0)),
            subsample=float(self.params.get("subsample", 0.9)),
            colsample_bytree=float(self.params.get("colsample_bytree", 0.9)),
            reg_alpha=float(self.params.get("reg_alpha", 0.0)),
            reg_lambda=float(self.params.get("reg_lambda", 1.0)),
            objective=str(self.params.get("objective", "reg:squarederror")),
            tree_method=str(self.params.get("tree_method", "hist")),
            random_state=int(self.params.get("random_state", 42)),
            n_jobs=int(self.params.get("n_jobs", -1)),
        )
        self.model.fit(x_train, y_train, sample_weight=sample_weight)
        return self

    def predict(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model is not trained.")
        x = self._predict_features(df, feature_cols)
        return self.model.predict(x)
