"""Unit tests for Phase 1 repository setup, config, reproducibility, and dataset inspection."""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from fracturelens.utils.config import get_project_root, load_config, resolve_path
from fracturelens.utils.dataset_inspector import inspect_fracatlas
from fracturelens.utils.reproducibility import configure_logging, set_global_seed


def test_default_config_loads_with_required_sections() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg["project"]["name"] == "FractureLens"
    assert cfg["model"]["architecture"] == "efficientnet_b0"
    assert cfg["preprocessing"]["image_size"] == 224
    assert cfg["training"]["seed"] == 42
    assert cfg["dataset"]["label_column"] == "fractured"


def test_load_config_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does_not_exist.yaml")


def test_load_config_missing_sections_raises(tmp_path: Path) -> None:
    bad_cfg = tmp_path / "bad.yaml"
    bad_cfg.write_text("project:\n  name: Test\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required sections"):
        load_config(bad_cfg)


def test_resolve_path_relative_and_absolute(tmp_path: Path) -> None:
    abs_path = tmp_path / "file.txt"
    assert resolve_path(abs_path) == abs_path
    assert resolve_path("data/FracAtlas", base_dir=tmp_path) == (tmp_path / "data/FracAtlas").resolve()
    assert (get_project_root() / "configs" / "default.yaml").is_file()


def test_set_global_seed_is_deterministic() -> None:
    status_a = set_global_seed(123)
    py_a = [random.random() for _ in range(3)]
    np_a = np.random.rand(3).tolist()

    status_b = set_global_seed(123)
    py_b = [random.random() for _ in range(3)]
    np_b = np.random.rand(3).tolist()

    assert status_a["python"] is True
    assert status_a["numpy"] is True
    assert status_a == status_b
    assert py_a == py_b
    assert np_a == np_b


def test_set_global_seed_rejects_negative() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        set_global_seed(-1)


def test_configure_logging_returns_fracturelens_logger() -> None:
    logger = configure_logging(level="DEBUG", json_format=True)
    assert logger.name == "fracturelens"


def test_inspect_fracatlas_missing_directory_reports_issue(tmp_path: Path) -> None:
    missing = tmp_path / "FracAtlas"
    report = inspect_fracatlas(missing)
    assert report["exists"] is False
    assert report["metadata_csv"] is None
    assert report["images"] is None
    assert len(report["issues"]) == 1
    assert "not found" in report["issues"][0].lower()


def test_inspect_fracatlas_on_synthetic_layout(tmp_path: Path) -> None:
    """Validate inspector logic against a temporary directory mimicking FracAtlas."""
    root = tmp_path / "FracAtlas"
    (root / "images" / "Fractured").mkdir(parents=True)
    (root / "images" / "Non-fractured").mkdir(parents=True)
    (root / "Annotations" / "YOLO").mkdir(parents=True)
    (root / "utilities" / "Fracture Split").mkdir(parents=True)

    # Dummy empty files for path inspection only
    (root / "images" / "Fractured" / "IMG001.jpg").write_bytes(b"")
    (root / "images" / "Non-fractured" / "IMG002.jpg").write_bytes(b"")
    (root / "Annotations" / "YOLO" / "IMG001.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

    df = pd.DataFrame(
        [
            {"image_id": "IMG001.jpg", "hand": 1, "leg": 0, "fractured": 1},
            {"image_id": "IMG002.jpg", "hand": 0, "leg": 1, "fractured": 0},
            {"image_id": "IMG003.jpg", "hand": 1, "leg": 0, "fractured": 0},
        ]
    )
    df.to_csv(root / "dataset.csv", index=False)
    pd.DataFrame({"image_id": ["IMG001.jpg"]}).to_csv(
        root / "utilities" / "Fracture Split" / "train.csv", index=False
    )

    report = inspect_fracatlas(root)
    assert report["exists"] is True
    assert report["metadata_csv"]["row_count"] == 3
    assert report["metadata_csv"]["label_distribution"] == {"0": 2, "1": 1}
    assert report["metadata_csv"]["patient_or_exam_id_columns"] == []
    assert any("patient-level independence" in w for w in report["leakage_warnings"])
    assert report["images"]["total_image_files"] == 2
    assert report["path_alignment"]["missing_on_disk_count"] == 1
    assert report["path_alignment"]["sample_missing_on_disk"] == ["IMG003.jpg"]
    assert "YOLO" in report["annotations"]["entries"]
    assert report["official_splits"]["split_files"]["train.csv"]["row_count"] == 1

    # Ensure JSON serializability
    json.dumps(report)


def test_gitignore_protects_dataset_and_checkpoints() -> None:
    gitignore = (get_project_root() / ".gitignore").read_text(encoding="utf-8")
    assert "data/*" in gitignore
    assert "!data/README.md" in gitignore
    assert "checkpoints/*" in gitignore
    assert "!checkpoints/.gitkeep" in gitignore
    assert "*.pth" in gitignore
    assert "*.zip" in gitignore
