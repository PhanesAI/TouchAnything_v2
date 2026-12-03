"""Portable configuration and path resolution (CLI > environment > paths.yaml > defaults)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Mapping

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

ENV_PATH_MAP: dict[str, str] = {
    "checkpoint": "TACTILE_CHECKPOINT",
    "mano_right_lbs": "TACTILE_MANO_RIGHT_LBS",
    "palmar_masks": "TACTILE_PALMAR_MASKS",
    "dinov3_repo": "TACTILE_DINOV3_REPO",
    "dinov3_weights": "TACTILE_DINOV3_WEIGHTS",
    "wilor_repo": "TACTILE_WILOR_REPO",
    "wilor_checkpoint": "TACTILE_WILOR_CHECKPOINT",
    "wilor_model_config": "TACTILE_WILOR_MODEL_CONFIG",
    "wilor_detector": "TACTILE_WILOR_DETECTOR",
    "wilor_mano_dir": "TACTILE_WILOR_MANO_DIR",
    "wilor_python": "TACTILE_WILOR_PYTHON",
}


def load_yaml(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_absolute():
        candidate = REPO_ROOT / target
        if candidate.is_file():
            target = candidate
    with target.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected mapping in YAML config: {target}")
    return data


def _resolve_path_value(key: str, value: str | Path | None) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if key == "wilor_python" and not ("/" in text or "\\" in text):
        return text
    path = Path(text).expanduser()
    if not path.is_absolute():
        path = (REPO_ROOT / path).resolve()
    return str(path)


def resolve_paths(
    paths_file: str | Path | None = None,
    overrides: Mapping[str, str | Path | None] | None = None,
) -> dict[str, str | None]:
    """Resolve resource paths with priority: overrides > TACTILE_* env > paths.yaml > paths.example.yaml."""
    if paths_file is not None:
        raw = load_yaml(paths_file)
    elif (REPO_ROOT / "configs" / "paths.yaml").is_file():
        raw = load_yaml(REPO_ROOT / "configs" / "paths.yaml")
    elif (REPO_ROOT / "configs" / "paths.example.yaml").is_file():
        raw = load_yaml(REPO_ROOT / "configs" / "paths.example.yaml")
    else:
        raw = {}

    resolved: dict[str, str | None] = {}
    for key, env_name in ENV_PATH_MAP.items():
        val: str | Path | None = raw.get(key)
        env_val = os.environ.get(env_name)
        if env_val:
            val = env_val
        if overrides and overrides.get(key) is not None:
            val = overrides[key]
        resolved[key] = _resolve_path_value(key, val)
    return resolved
