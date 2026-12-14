from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def resolve_config(path: str | Path) -> dict[str, Any]:
    cfg = copy.deepcopy(load_yaml(path))
    env_device = os.environ.get("NEUROSEP_DEVICE")
    if env_device:
        cfg.setdefault("model", {})["device"] = env_device
    cfg["_config_path"] = str(Path(path).resolve())
    return cfg


def dump_yaml(data: dict[str, Any], path: str | Path) -> None:
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
