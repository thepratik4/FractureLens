"""Unit tests for Phase 3 EfficientNet-B0 model, utilities, and checkpoint compatibility."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from fracturelens.models.efficientnet import (
    ModelConfig,
    build_checkpoint_metadata,
    build_model,
    count_parameters,
    count_total_parameters,
    count_trainable_parameters,
    freeze_backbone,
    load_checkpoint,
    resolve_device,
    save_checkpoint,
    unfreeze_backbone,
    unfreeze_last_n_blocks,
    validate_model_config,
)
from fracturelens.utils.config import load_config

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
TORCHVISION_AVAILABLE = importlib.util.find_spec("torchvision") is not None
HAS_TORCH_STACK = TORCH_AVAILABLE and TORCHVISION_AVAILABLE
MISSING_REASON = (
    "torch and/or torchvision are not installed in this Python environment. "
    "Install requirements.txt in a Python 3.11 venv or run in Google Colab."
)


def test_default_model_config_validates() -> None:
    cfg = load_config("configs/default.yaml")
    model_cfg = validate_model_config(cfg)
    assert isinstance(model_cfg, ModelConfig)
    assert model_cfg.architecture == "efficientnet_b0"
    assert model_cfg.input_channels == 3
    assert model_cfg.image_size == 224
    assert model_cfg.num_classes == 1
    assert model_cfg.pretrained is True
    assert model_cfg.weights_enum == "IMAGENET1K_V1"
    assert 0.0 <= model_cfg.dropout < 1.0
    assert model_cfg.freeze_backbone is True
    assert model_cfg.unfreeze_last_n_blocks == 3
    assert model_cfg.target_gradcam_layer == "features.8"


@pytest.mark.parametrize(
    ("bad_override", "match"),
    [
        ({"architecture": "resnet50"}, "Unsupported architecture"),
        ({"input_channels": 1}, "3-channel RGB"),
        ({"image_size": 16}, "image_size must be >= 32"),
        ({"num_classes": 2}, "num_classes must be 1"),
        ({"weights_enum": "UNKNOWN_WEIGHTS"}, "Unsupported weights_enum"),
        ({"dropout": 1.0}, "dropout must be in"),
        ({"dropout": -0.1}, "dropout must be in"),
        ({"freeze_backbone": "yes"}, "freeze_backbone must be a boolean"),
        ({"unfreeze_last_n_blocks": -2}, "non-negative integer"),
        ({"target_gradcam_layer": ""}, "non-empty string"),
    ],
)
def test_invalid_model_config_raises(bad_override: dict[str, object], match: str) -> None:
    cfg = load_config("configs/default.yaml")
    cfg["model"].update(bad_override)
    with pytest.raises(ValueError, match=match):
        validate_model_config(cfg)


def test_build_checkpoint_metadata_structure() -> None:
    cfg = load_config("configs/default.yaml")
    meta = build_checkpoint_metadata(cfg, extra={"stage": "stage1"})
    assert meta["architecture"] == "efficientnet_b0"
    assert meta["input_channels"] == 3
    assert meta["image_size"] == 224
    assert meta["num_classes"] == 1
    assert meta["class_mapping"] == {"0": "No fracture", "1": "Fracture"}
    assert len(meta["normalization"]["mean"]) == 3
    assert len(meta["normalization"]["std"]) == 3
    assert meta["model_config"]["architecture"] == "efficientnet_b0"
    assert meta["extra"] == {"stage": "stage1"}


def test_build_model_reports_missing_torch_explicitly() -> None:
    if HAS_TORCH_STACK:
        pytest.skip("torch/torchvision are installed; missing-dependency guard not applicable.")
    cfg = load_config("configs/default.yaml")
    with pytest.raises(ImportError, match="requirements.txt"):
        build_model(cfg, pretrained_override=False)


@pytest.mark.skipif(not HAS_TORCH_STACK, reason=MISSING_REASON)
def test_model_initialization_forward_pass_and_cpu_inference() -> None:
    import torch

    cfg = load_config("configs/default.yaml")
    model = build_model(cfg, pretrained_override=False, device="cpu")
    model.eval()

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        logits = model(x)

    assert tuple(logits.shape) == (2, 1)
    assert logits.dtype == torch.float32
    assert logits.device.type == "cpu"

    # Confirm raw logits are BCEWithLogitsLoss compatible (no sigmoid inside forward)
    targets = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
    loss = torch.nn.BCEWithLogitsLoss()(logits, targets)
    assert torch.isfinite(loss)

    # Confirm Grad-CAM target layer matches final EfficientNet-B0 conv block
    assert model.get_gradcam_target_layer() is model.backbone.features[-1]

    # Reject wrong input channels / rank
    with pytest.raises(ValueError, match="3 input channels"):
        model(torch.randn(1, 1, 224, 224))
    with pytest.raises(ValueError, match="4D input tensor"):
        model(torch.randn(3, 224, 224))


@pytest.mark.skipif(not HAS_TORCH_STACK, reason=MISSING_REASON)
def test_parameter_counting_and_freeze_unfreeze() -> None:
    cfg = load_config("configs/default.yaml")
    model = build_model(cfg, pretrained_override=False, freeze_backbone_override=True)

    frozen_counts = count_parameters(model)
    assert frozen_counts["total"] == count_total_parameters(model)
    assert frozen_counts["trainable"] == count_trainable_parameters(model)
    assert frozen_counts["frozen"] > 0
    # Only final Linear(1280, 1) should be trainable when backbone is frozen
    assert frozen_counts["trainable"] == 1281

    # Partial unfreeze (Stage 2 fine-tuning)
    partial_counts = unfreeze_last_n_blocks(model, 3)
    assert frozen_counts["trainable"] < partial_counts["trainable"] < partial_counts["total"]

    # Re-freeze via module helper
    refrozen_counts = freeze_backbone(model)
    assert refrozen_counts["trainable"] == frozen_counts["trainable"]

    # Full unfreeze
    full_counts = unfreeze_backbone(model)
    assert full_counts["trainable"] == full_counts["total"]
    assert full_counts["frozen"] == 0

    with pytest.raises(ValueError, match="non-negative"):
        unfreeze_last_n_blocks(model, -1)
    with pytest.raises(ValueError, match="only has"):
        unfreeze_last_n_blocks(model, 99)


@pytest.mark.skipif(not HAS_TORCH_STACK, reason=MISSING_REASON)
def test_adamw_and_device_resolution() -> None:
    import torch

    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda", "mps"}
    with pytest.raises(ValueError, match="Invalid device"):
        resolve_device("tpu_invalid")

    cfg = load_config("configs/default.yaml")
    model = build_model(cfg, pretrained_override=False, device="cpu")
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=1e-3,
        weight_decay=0.01,
    )
    x = torch.randn(2, 3, 224, 224)
    y = torch.tensor([[1.0], [0.0]], dtype=torch.float32)
    loss = torch.nn.BCEWithLogitsLoss()(model(x), y)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    assert torch.isfinite(loss)


@pytest.mark.skipif(not HAS_TORCH_STACK, reason=MISSING_REASON)
def test_checkpoint_save_load_and_incompatible_handling(tmp_path: Path) -> None:
    import torch

    cfg = load_config("configs/default.yaml")
    model = build_model(cfg, pretrained_override=False, device="cpu")
    model.eval()
    ckpt_path = tmp_path / "model.pt"

    saved_path = save_checkpoint(
        model,
        ckpt_path,
        cfg,
        epoch=3,
        best_metric=0.81,
        metadata_extra={"note": "synthetic-unit-test"},
    )
    assert saved_path.is_file()

    reloaded, payload = load_checkpoint(saved_path, device="cpu")
    reloaded.eval()
    assert payload["epoch"] == 3
    assert payload["best_metric"] == pytest.approx(0.81)
    assert payload["metadata"]["architecture"] == "efficientnet_b0"
    assert payload["metadata"]["class_mapping"] == {"0": "No fracture", "1": "Fracture"}
    assert payload["metadata"]["normalization"]["mean"] == cfg["preprocessing"]["mean"]

    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert torch.allclose(model(x), reloaded(x), atol=1e-6)

    # Missing checkpoint
    with pytest.raises(FileNotFoundError, match="not found"):
        load_checkpoint(tmp_path / "missing.pt", device="cpu")

    # Incompatible checkpoint missing metadata
    bad_ckpt = tmp_path / "bad.pt"
    torch.save({"state_dict": {}}, bad_ckpt)
    with pytest.raises(ValueError, match="missing required key"):
        load_checkpoint(bad_ckpt, device="cpu")
