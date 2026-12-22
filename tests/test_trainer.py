"""Unit and smoke tests for Phase 4 two-stage trainer and Google Colab notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from fracturelens.models.efficientnet import load_checkpoint
from fracturelens.training.trainer import (
    compute_binary_metrics,
    select_best_threshold,
    train_two_stage,
)
from fracturelens.utils.config import get_project_root, load_config


def _make_synthetic_splits(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7)
    train_rows = []
    val_rows = []

    for split, rows, count in [("train", train_rows, 8), ("val", val_rows, 4)]:
        for i in range(count):
            label = 1 if i < count // 2 else 0
            # Give slight deterministic signal so metrics are well-formed
            base = 160 if label == 1 else 80
            arr = np.clip(rng.normal(base, 25, size=(64, 64)), 0, 255).astype(np.uint8)
            img_path = root / f"{split}_{i}.png"
            Image.fromarray(arr, mode="L").save(img_path)
            rows.append(
                {
                    "image_id": img_path.name,
                    "image_path": str(img_path),
                    "label": label,
                }
            )
    return pd.DataFrame(train_rows), pd.DataFrame(val_rows)


def test_compute_binary_metrics_and_threshold_selection() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.1, 0.2, 0.35, 0.45, 0.8, 0.9])

    m = compute_binary_metrics(y_true, y_prob, threshold=0.4)
    assert m["accuracy"] == 1.0
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["specificity"] == 1.0
    assert m["f1"] == 1.0
    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0

    best = select_best_threshold(y_true, y_prob, metric="f1")
    assert 0.35 < float(best["threshold"]) <= 0.45
    assert float(best["score"]) == 1.0


def test_two_stage_trainer_smoke_cpu(tmp_path: Path) -> None:
    train_df, val_df = _make_synthetic_splits(tmp_path / "imgs")
    cfg = load_config("configs/default.yaml")
    cfg["training"]["batch_size"] = 4
    cfg["training"]["num_workers"] = 0
    cfg["training"]["mixed_precision"] = False
    cfg["training"]["stage1_head_only"]["epochs"] = 1
    cfg["training"]["stage2_finetune"]["epochs"] = 1
    cfg["training"]["stage2_finetune"]["unfreeze_last_n_blocks"] = 1

    out_dir = tmp_path / "run"
    summary = train_two_stage(
        config=cfg,
        train_df=train_df,
        val_df=val_df,
        output_dir=out_dir,
        pretrained_override=False,
        device_override="cpu",
    )

    assert (out_dir / "stage1_best.pth").is_file()
    assert (out_dir / "stage2_best.pth").is_file()
    assert (out_dir / "best_model.pth").is_file()
    assert (out_dir / "training_history.json").is_file()
    assert (out_dir / "training_summary.json").is_file()

    history = json.loads((out_dir / "training_history.json").read_text(encoding="utf-8"))
    assert len(history) == 2
    assert history[0]["stage"] == "stage1_head_only"
    assert history[1]["stage"] == "stage2_finetune"

    assert summary["train_samples"] == 8
    assert summary["val_samples"] == 4
    assert "selected_threshold" in summary

    # Confirm exported checkpoint reloads cleanly on CPU
    model, payload = load_checkpoint(out_dir / "best_model.pth", device="cpu")
    assert model is not None
    assert "selected_threshold" in payload["metadata"]["extra"]


def test_colab_notebook_structure_and_python_syntax() -> None:
    nb_path = get_project_root() / "notebooks" / "fracture_training_colab.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 12

    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) == 11

    all_code_text = "\n".join("".join(c["source"]) for c in code_cells)
    # Ensure notebook reuses repo modules instead of duplicating model/transforms
    assert "from fracturelens.training.trainer import" in all_code_text
    assert "from fracturelens.data.dataset import" in all_code_text
    assert "from fracturelens.models.efficientnet import" in all_code_text
    assert "class FractureEfficientNetB0" not in all_code_text
    assert "transforms.ColorJitter" not in all_code_text

    # Syntax-check every code cell after stripping IPython `!` shell magics
    for cell in code_cells:
        cleaned_lines = [
            f"{line[: len(line) - len(line.lstrip())]}pass\n"
            if line.lstrip().startswith("!")
            else line
            for line in cell["source"]
        ]
        ast.parse("".join(cleaned_lines), filename=cell["id"])
