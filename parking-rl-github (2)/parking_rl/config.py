"""Config loading. All tunables live in ``config.yaml`` at the project root."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def _deep_update(dst: dict, src: dict) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_update(dst[k], v)
        else:
            dst[k] = v


def load_config(path: str | Path | None = None, stage: int | None = None) -> dict[str, Any]:
    """Load the YAML config as a plain nested dict and fill derived defaults.

    If ``stage == 2``, the values under ``stage2.overrides`` replace the global ones
    (e.g. a lower max_speed, larger collision penalty, larger gamma).
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if stage == 2:
        _deep_update(cfg, cfg["stage2"].get("overrides") or {})
    elif stage == "nav":  # v2 ray-based navigation: vehicle / reward / sac values from cfg["nav"]
        nav = cfg["nav"]
        _deep_update(cfg, {k: nav[k] for k in ("vehicle", "reward", "sac") if k in nav})
    cfg["_stage"] = stage
    veh = cfg["vehicle"]
    if veh.get("rear_overhang") is None:
        veh["rear_overhang"] = (veh["length"] - veh["wheelbase"]) / 2.0
    return cfg


def resolve_path(cfg: dict[str, Any], key: str) -> Path:
    """Return an output directory from ``cfg['paths']`` (relative to project root) and create it."""
    p = Path(cfg["paths"][key])
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    p.mkdir(parents=True, exist_ok=True)
    return p


def copy_config(cfg: dict[str, Any]) -> dict[str, Any]:
    return copy.deepcopy(cfg)
