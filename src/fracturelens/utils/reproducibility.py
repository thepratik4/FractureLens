"""Reproducibility seeding and structured logging configuration."""

from __future__ import annotations

import json
import logging
import os
import random
from datetime import UTC, datetime
from typing import Any

import numpy as np


class _JsonFormatter(logging.Formatter):
    """Minimal JSON log formatter for structured logging."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=True)


def configure_logging(level: str = "INFO", json_format: bool = False) -> logging.Logger:
    """Configure root logging for FractureLens.

    Args:
        level: Standard Python logging level name (e.g. ``"INFO"``, ``"DEBUG"``).
        json_format: Emit JSON-formatted log lines when ``True``.

    Returns:
        The ``fracturelens`` logger instance.
    """
    log_level = getattr(logging, level.upper(), logging.INFO)
    root = logging.getLogger()
    root.setLevel(log_level)

    if not root.handlers:
        handler = logging.StreamHandler()
        root.addHandler(handler)

    formatter: logging.Formatter = (
        _JsonFormatter()
        if json_format
        else logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s")
    )
    for handler in root.handlers:
        handler.setFormatter(formatter)

    logger = logging.getLogger("fracturelens")
    logger.setLevel(log_level)
    return logger


def set_global_seed(seed: int = 42, deterministic_torch: bool = True) -> dict[str, Any]:
    """Set random seeds across Python, NumPy, and PyTorch (when installed).

    Args:
        seed: Non-negative integer seed value.
        deterministic_torch: Enable deterministic cuDNN/algorithm flags if PyTorch is available.

    Returns:
        Dictionary describing which backends were seeded.
    """
    if seed < 0:
        raise ValueError(f"Seed must be non-negative, got {seed}.")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)

    status: dict[str, Any] = {
        "seed": seed,
        "python": True,
        "numpy": True,
        "torch": False,
        "cuda_available": False,
        "deterministic_torch": False,
    }

    try:
        import torch  # type: ignore[import-not-found]
    except ImportError:
        return status

    torch.manual_seed(seed)
    status["torch"] = True
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        status["cuda_available"] = True

    if deterministic_torch:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        status["deterministic_torch"] = True

    return status
