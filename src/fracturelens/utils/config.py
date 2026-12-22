"""YAML configuration loading and validation utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

REQUIRED_TOP_LEVEL_KEYS = (
    "project",
    "paths",
    "dataset",
    "preprocessing",
    "model",
    "training",
    "evaluation",
    "explainability",
    "api",
    "logging",
)


def get_project_root() -> Path:
    """Return the repository root directory relative to this module."""
    return Path(__file__).resolve().parents[3]


def load_config(config_path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load and minimally validate a YAML configuration file.

    Args:
        config_path: Absolute or relative path to the YAML configuration file.

    Returns:
        Parsed configuration dictionary.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If the file is not a mapping or is missing required sections.
    """
    path = Path(config_path)
    if not path.is_absolute():
        candidate = Path.cwd() / path
        path = candidate if candidate.exists() else get_project_root() / path

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if not isinstance(data, dict):
        raise ValueError(f"Configuration must be a YAML mapping, got {type(data).__name__}.")

    missing = [key for key in REQUIRED_TOP_LEVEL_KEYS if key not in data]
    if missing:
        raise ValueError(f"Configuration is missing required sections: {', '.join(missing)}")

    return data


def resolve_path(path_value: str | Path, base_dir: str | Path | None = None) -> Path:
    """Resolve a path relative to ``base_dir`` (or the repository root if omitted)."""
    path = Path(path_value)
    if path.is_absolute():
        return path
    root = Path(base_dir) if base_dir is not None else get_project_root()
    return (root / path).resolve()
