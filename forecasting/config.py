from __future__ import annotations

import re
from pathlib import Path
import pandas as pd


def load_yaml(path: str | Path) -> dict:
    """Load a YAML file and return it as a dictionary."""
    try:
        import yaml  # type: ignore[reportMissingImports]
    except ImportError as exc:
        raise ImportError("PyYAML is required. Install with: pip install pyyaml") from exc

    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {p}")
    return data


def dump_yaml(path: str | Path, cfg: dict) -> None:
    """Persist a dictionary config to a YAML file."""
    import yaml  # type: ignore[reportMissingImports]

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)


def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge two dictionaries where override wins."""
    out = dict(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> dict:
    """Load a single yaml config."""
    return load_yaml(path)


def build_config(
    *,
    base_path: str | Path,
    model_path: str | Path,
    experiment_name: str,
) -> dict:
    """Build a resolved experiment config from base and model config files."""
    cfg = load_yaml(base_path)
    cfg = deep_merge(cfg, load_yaml(model_path))
    cfg["experiment_name"] = experiment_name
    return cfg


def slugify(name: str) -> str:
    """Convert arbitrary experiment name into a filesystem-safe slug."""
    s = name.strip().lower()
    s = re.sub(r"\s+", "_", s)
    s = re.sub(r"[^a-z0-9._-]", "", s)
    return s or "experiment"


def resolve_feature_store_path(cfg: dict) -> str:
    """Resolve feature store path from config."""
    path = cfg.get("feature_store", {}).get("out_path")
    if path is None:
        raise KeyError("Missing feature store path. Set 'feature_store.out_path' in config.")
    return str(path)


def load_table(path: str | Path) -> pd.DataFrame:
    """Load tabular data from parquet or CSV file."""
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    raise ValueError(f"Unsupported file extension: {p.suffix}")


def experiment_dir(cfg: dict) -> Path:
    """Return the output directory for the current experiment config."""
    name = slugify(str(cfg.get("experiment_name", "experiment")))
    root = Path(cfg.get("outputs_root", "./outputs/experiments"))
    output_layout = cfg.get("output_layout", {})
    if isinstance(output_layout, dict) and bool(output_layout.get("horizon_first", False)):
        horizon = cfg.get("horizon")
        if horizon is None:
            raise KeyError("Missing horizon. Set 'horizon' when output_layout.horizon_first=true.")
        prefix = str(output_layout.get("horizon_prefix", "horizon"))
        return root / f"{prefix}{int(horizon)}" / name
    return root / name


def save_experiment_config(exp_dir: Path, cfg: dict) -> Path:
    """Save the resolved experiment config inside the experiment directory."""
    path = exp_dir / "experiment.yaml"
    dump_yaml(path, cfg)
    return path


def ensure_new_experiment_dir(cfg: dict) -> Path:
    """Create a fresh experiment directory and prevent overwriting existing runs."""
    exp_dir = experiment_dir(cfg)
    if exp_dir.exists():
        raise FileExistsError(
            f"Experiment output already exists: {exp_dir}\n"
            "Use a new experiment_name to avoid overwriting."
        )
    exp_dir.mkdir(parents=True, exist_ok=True)
    save_experiment_config(exp_dir, cfg)
    return exp_dir
