from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from models.ml.base import ForecastModel


class RidgeModel(ForecastModel):
    """Ridge regression with numeric scaling and categorical one-hot encoding."""

    def __init__(self, params: dict, zone_col: str):
        self.params = dict(params)
        self.zone_col = zone_col
        self.model: Pipeline | None = None

    def fit(
        self,
        train_df: pd.DataFrame,
        feature_cols: list[str],
        target_col: str,
        sample_weight: np.ndarray | None = None,
    ) -> "RidgeModel":
        x_train = train_df[feature_cols].copy()
        y_train = train_df[target_col].values

        categorical_cols = [
            c
            for c in x_train.columns
            if pd.api.types.is_object_dtype(x_train[c]) or isinstance(x_train[c].dtype, pd.CategoricalDtype)
        ]
        numeric_cols = [c for c in x_train.columns if c not in categorical_cols]

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "num",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy=str(self.params.get("numeric_impute_strategy", "median")))),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numeric_cols,
                ),
                (
                    "cat",
                    Pipeline(
                        steps=[
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)),
                        ]
                    ),
                    categorical_cols,
                ),
            ],
            remainder="drop",
        )

        self.model = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                (
                    "regressor",
                    Ridge(
                        alpha=float(self.params.get("alpha", 1.0)),
                        fit_intercept=bool(self.params.get("fit_intercept", True)),
                        random_state=int(self.params.get("random_state", 42)),
                    ),
                ),
            ]
        )
        fit_params = {"regressor__sample_weight": sample_weight} if sample_weight is not None else {}
        self.model.fit(x_train, y_train, **fit_params)
        return self

    def predict(self, df: pd.DataFrame, feature_cols: list[str]) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Model is not trained.")
        return self.model.predict(df[feature_cols].copy())
