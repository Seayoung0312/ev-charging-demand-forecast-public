from __future__ import annotations

from typing import Callable

from models.ml.base import ForecastModel

_REGISTRY: dict[str, Callable[[dict, str], ForecastModel]] = {}


def register_model(name: str, builder: Callable[[dict, str], ForecastModel]) -> None:
    """Register a tabular model builder by name."""
    key = name.lower().strip()
    if not key:
        raise ValueError("Model name cannot be empty")
    _REGISTRY[key] = builder


def create_registered_model(*, model_name: str, model_params: dict, zone_col: str) -> ForecastModel:
    """Create a registered tabular model from model name and params."""
    key = model_name.lower().strip()
    if key not in _REGISTRY:
        supported = ", ".join(sorted(_REGISTRY.keys()))
        raise ValueError(f"Unsupported model name: {model_name}. Supported: {supported}")
    return _REGISTRY[key](model_params, zone_col)
