from __future__ import annotations

from models.ml.base import ForecastModel
from models.ml.registry import create_registered_model, register_model


def _build_lgbm(model_params: dict, zone_col: str) -> ForecastModel:
    """Build LGBM model instance (lazy import to avoid loading lightgbm unconditionally)."""
    from models.ml.lgbm_model import LGBMModel
    return LGBMModel(model_params, zone_col=zone_col)


def _build_naive(model_params: dict, zone_col: str) -> ForecastModel:
    """Build one-column naive baseline model instance."""
    from models.ml.naive_model import NaiveModel
    return NaiveModel(model_params)


def _build_seasonal_naive(model_params: dict, zone_col: str) -> ForecastModel:
    """Build seasonal naive baseline model instance."""
    from models.ml.seasonal_naive_model import SeasonalNaiveModel
    return SeasonalNaiveModel(model_params)


def _build_moving_avg(model_params: dict, zone_col: str) -> ForecastModel:
    """Build moving-average baseline model instance."""
    from models.ml.moving_avg_model import MovingAvgModel
    return MovingAvgModel(model_params)


def _build_ridge(model_params: dict, zone_col: str) -> ForecastModel:
    """Build Ridge regression model instance."""
    from models.ml.ridge_model import RidgeModel
    return RidgeModel(model_params, zone_col=zone_col)


def _build_xgb(model_params: dict, zone_col: str) -> ForecastModel:
    """Build XGBoost model instance."""
    from models.ml.xgb_model import XGBModel
    return XGBModel(model_params, zone_col=zone_col)


register_model("lgbm", _build_lgbm)
register_model("naive", _build_naive)
register_model("seasonal_naive", _build_seasonal_naive)
register_model("moving_avg", _build_moving_avg)
register_model("ridge", _build_ridge)
register_model("xgb", _build_xgb)
register_model("xgboost", _build_xgb)


def create_model(*, model_name: str, model_params: dict, zone_col: str) -> ForecastModel:
    """Factory entrypoint that delegates creation to the registry."""
    return create_registered_model(
        model_name=model_name,
        model_params=model_params,
        zone_col=zone_col,
    )
