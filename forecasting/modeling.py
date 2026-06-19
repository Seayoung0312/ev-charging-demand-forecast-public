from __future__ import annotations

from models.ml.factory import create_model


def get_model_family(cfg: dict) -> str:
    """Return model family from config, defaulting to tabular."""
    return str(cfg.get("model", {}).get("family", "tabular")).lower()


def get_model_name(cfg: dict) -> str:
    """Return model name from config."""
    return str(cfg.get("model", {}).get("name", "lgbm"))


def get_model_params(cfg: dict, override: dict | None = None) -> dict:
    """Return model params with optional trial override values applied."""
    base = dict(cfg.get("model", {}).get("params", {}))
    if override:
        base.update(override)
    return base


def create_model_from_cfg(cfg: dict, params: dict | None = None):
    """Create a tabular model instance using factory and resolved config values."""
    return create_model(
        model_name=get_model_name(cfg),
        model_params=params if params is not None else get_model_params(cfg),
        zone_col=cfg["zone_col"],
    )
