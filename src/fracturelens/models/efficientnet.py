"""EfficientNet-B0 binary classification model and checkpoint utilities for FractureLens.

Pretrained Weights Provenance & Licensing:
    When ``pretrained=True``, this module loads ``EfficientNet_B0_Weights.IMAGENET1K_V1``
    from ``torchvision.models``. The Torchvision source code is licensed under
    BSD-3-Clause; pretrained ImageNet-1K weights may carry terms derived from the
    ImageNet dataset (traditionally non-commercial research and educational use).
    See ``data/README.md`` for full documentation.

Output Contract:
    The forward pass returns raw unnormalized binary logits with shape ``[B, 1]``
    compatible with ``torch.nn.BCEWithLogitsLoss``. Do NOT apply sigmoid inside
    ``forward()``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

SUPPORTED_ARCHITECTURES: tuple[str, ...] = ("efficientnet_b0",)
SUPPORTED_WEIGHTS: tuple[str, ...] = ("IMAGENET1K_V1",)

DEFAULT_IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
DEFAULT_IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
DEFAULT_CLASS_MAPPING: dict[str, str] = {"0": "No fracture", "1": "Fracture"}


def _import_torch() -> Any:
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required for EfficientNet-B0 model operations. "
            "Install dependencies in a Python 3.11 environment using "
            "`pip install -r requirements.txt` (or run in Google Colab)."
        ) from exc
    return torch


def _import_torchvision_models() -> Any:
    try:
        from torchvision import models  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Torchvision is required to construct EfficientNet-B0. "
            "Install dependencies in a Python 3.11 environment using "
            "`pip install -r requirements.txt` (or run in Google Colab)."
        ) from exc
    return models


@dataclass(frozen=True)
class ModelConfig:
    """Validated configuration schema for the EfficientNet-B0 binary classifier."""

    architecture: str = "efficientnet_b0"
    input_channels: int = 3
    image_size: int = 224
    num_classes: int = 1
    pretrained: bool = True
    weights_enum: str = "IMAGENET1K_V1"
    dropout: float = 0.3
    freeze_backbone: bool = True
    unfreeze_last_n_blocks: int = 3
    target_gradcam_layer: str = "features.8"
    checkpoint_version: str = "1.0"

    def validate(self) -> ModelConfig:
        """Validate model hyperparameter invariants and raise ``ValueError`` on mismatch."""
        if self.architecture not in SUPPORTED_ARCHITECTURES:
            raise ValueError(
                f"Unsupported architecture '{self.architecture}'. "
                f"Supported: {', '.join(SUPPORTED_ARCHITECTURES)}."
            )
        if not isinstance(self.input_channels, int) or isinstance(self.input_channels, bool):
            raise ValueError("input_channels must be an integer.")
        if self.input_channels != 3:
            raise ValueError(
                f"EfficientNet-B0 expects 3-channel RGB input, got input_channels={self.input_channels}."
            )
        if not isinstance(self.image_size, int) or isinstance(self.image_size, bool):
            raise ValueError("image_size must be an integer.")
        if self.image_size < 32:
            raise ValueError(f"image_size must be >= 32, got {self.image_size}.")
        if not isinstance(self.num_classes, int) or isinstance(self.num_classes, bool):
            raise ValueError("num_classes must be an integer.")
        if self.num_classes != 1:
            raise ValueError(
                "FractureLens uses a single binary logit for BCEWithLogitsLoss; "
                f"num_classes must be 1, got {self.num_classes}."
            )
        if not isinstance(self.pretrained, bool):
            raise ValueError("pretrained must be a boolean.")
        if self.pretrained and self.weights_enum not in SUPPORTED_WEIGHTS:
            raise ValueError(
                f"Unsupported weights_enum '{self.weights_enum}'. "
                f"Supported: {', '.join(SUPPORTED_WEIGHTS)}."
            )
        if not isinstance(self.dropout, (int, float)) or isinstance(self.dropout, bool):
            raise ValueError("dropout must be a float in [0.0, 1.0).")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0.0, 1.0), got {self.dropout}.")
        if not isinstance(self.freeze_backbone, bool):
            raise ValueError("freeze_backbone must be a boolean.")
        if (
            not isinstance(self.unfreeze_last_n_blocks, int)
            or isinstance(self.unfreeze_last_n_blocks, bool)
            or self.unfreeze_last_n_blocks < 0
        ):
            raise ValueError(
                f"unfreeze_last_n_blocks must be a non-negative integer, got {self.unfreeze_last_n_blocks}."
            )
        if not self.target_gradcam_layer or not isinstance(self.target_gradcam_layer, str):
            raise ValueError("target_gradcam_layer must be a non-empty string.")
        return self

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain JSON/checkpoint-safe dictionary."""
        return asdict(self)


def validate_model_config(config: dict[str, Any]) -> ModelConfig:
    """Extract and validate ``ModelConfig`` from a full project or model config dict."""
    model_section = config["model"] if "model" in config and isinstance(config["model"], dict) else config
    if not isinstance(model_section, dict):
        raise ValueError("Model configuration must be a mapping.")

    prep_section = config.get("preprocessing", {}) if isinstance(config.get("preprocessing"), dict) else {}
    image_size = model_section.get("image_size", prep_section.get("image_size", 224))
    input_channels = model_section.get("input_channels", prep_section.get("channels", 3))

    cfg = ModelConfig(
        architecture=model_section.get("architecture", "efficientnet_b0"),
        input_channels=input_channels,
        image_size=image_size,
        num_classes=model_section.get("num_classes", 1),
        pretrained=model_section.get("pretrained", True),
        weights_enum=model_section.get("weights_enum", "IMAGENET1K_V1"),
        dropout=model_section.get("dropout", 0.3),
        freeze_backbone=model_section.get("freeze_backbone", True),
        unfreeze_last_n_blocks=model_section.get("unfreeze_last_n_blocks", 3),
        target_gradcam_layer=model_section.get("target_gradcam_layer", "features.8"),
        checkpoint_version=str(model_section.get("checkpoint_version", "1.0")),
    )
    return cfg.validate()


def build_checkpoint_metadata(
    config: dict[str, Any],
    *,
    class_names: Sequence[str] | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Construct self-describing checkpoint metadata for inference and API validation."""
    model_cfg = validate_model_config(config)
    prep = config.get("preprocessing", {}) if isinstance(config.get("preprocessing"), dict) else {}
    ds_cfg = config.get("dataset", {}) if isinstance(config.get("dataset"), dict) else {}

    names = list(class_names or ds_cfg.get("class_names") or ["No fracture", "Fracture"])
    if len(names) != 2:
        raise ValueError(f"Expected 2 binary class names, got {names}.")
    class_mapping = {"0": str(names[0]), "1": str(names[1])}

    mean = [float(v) for v in prep.get("mean", DEFAULT_IMAGENET_MEAN)]
    std = [float(v) for v in prep.get("std", DEFAULT_IMAGENET_STD)]
    if len(mean) != 3 or len(std) != 3:
        raise ValueError("Normalization mean and std must each have length 3.")

    metadata: dict[str, Any] = {
        "architecture": model_cfg.architecture,
        "checkpoint_version": model_cfg.checkpoint_version,
        "input_channels": model_cfg.input_channels,
        "image_size": model_cfg.image_size,
        "num_classes": model_cfg.num_classes,
        "class_mapping": class_mapping,
        "normalization": {"mean": mean, "std": std},
        "target_gradcam_layer": model_cfg.target_gradcam_layer,
        "model_config": model_cfg.to_dict(),
    }
    if extra:
        metadata["extra"] = dict(extra)
    return metadata


def resolve_device(device: str = "auto") -> Any:
    """Resolve execution device (CUDA → MPS → CPU) with explicit validation."""
    torch = _import_torch()
    normalized = device.strip().lower()

    if normalized == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    if normalized == "cpu":
        return torch.device("cpu")

    if normalized.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(f"Requested device '{device}' is unavailable (CUDA not detected).")
        return torch.device(normalized)

    if normalized == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise RuntimeError("Requested device 'mps' is unavailable on this host.")
        return torch.device("mps")

    raise ValueError(
        f"Invalid device specification '{device}'. Use 'auto', 'cpu', 'cuda', 'cuda:<idx>', or 'mps'."
    )


def count_total_parameters(model: Any) -> int:
    """Return total number of parameters in a PyTorch module."""
    return int(sum(param.numel() for param in model.parameters()))


def count_trainable_parameters(model: Any) -> int:
    """Return number of parameters with ``requires_grad=True``."""
    return int(sum(param.numel() for param in model.parameters() if param.requires_grad))


def count_parameters(model: Any) -> dict[str, int]:
    """Return total, trainable, and frozen parameter counts for a PyTorch module."""
    total = count_total_parameters(model)
    trainable = count_trainable_parameters(model)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def freeze_backbone(model: Any) -> dict[str, int]:
    """Freeze all backbone feature parameters while keeping the classification head trainable."""
    backbone = getattr(model, "backbone", model)
    for param in backbone.features.parameters():
        param.requires_grad = False
    for param in backbone.classifier.parameters():
        param.requires_grad = True
    return count_parameters(model)


def unfreeze_backbone(model: Any) -> dict[str, int]:
    """Unfreeze all backbone and classification head parameters."""
    backbone = getattr(model, "backbone", model)
    for param in backbone.parameters():
        param.requires_grad = True
    return count_parameters(model)


def unfreeze_last_n_blocks(model: Any, n_blocks: int) -> dict[str, int]:
    """Freeze backbone features, then unfreeze the final ``n_blocks`` blocks and classifier.

    Args:
        model: ``FractureEfficientNetB0`` instance (or Torchvision EfficientNet backbone).
        n_blocks: Number of trailing blocks in ``features`` to unfreeze (``0`` freezes all).

    Returns:
        Updated parameter count dictionary.
    """
    backbone = getattr(model, "backbone", model)
    total_blocks = len(backbone.features)
    if not isinstance(n_blocks, int) or isinstance(n_blocks, bool) or n_blocks < 0:
        raise ValueError(f"n_blocks must be a non-negative integer, got {n_blocks}.")
    if n_blocks > total_blocks:
        raise ValueError(
            f"Requested n_blocks={n_blocks}, but EfficientNet backbone only has {total_blocks} blocks."
        )

    freeze_backbone(model)
    if n_blocks > 0:
        for block in backbone.features[total_blocks - n_blocks :]:
            for param in block.parameters():
                param.requires_grad = True
    return count_parameters(model)


def _create_efficientnet_b0_class() -> type:
    """Create the ``FractureEfficientNetB0`` ``nn.Module`` subclass on demand."""
    torch = _import_torch()
    models = _import_torchvision_models()
    nn = torch.nn

    class FractureEfficientNetB0(nn.Module):
        """EfficientNet-B0 with a single-logit binary classification head.

        Outputs raw logits of shape ``[B, 1]`` for use with ``BCEWithLogitsLoss``.
        Sigmoid is intentionally NOT applied in ``forward()``.
        """

        def __init__(self, model_config: ModelConfig) -> None:
            super().__init__()
            model_config.validate()
            self.model_config = model_config

            weights = None
            if model_config.pretrained:
                weights_enum_cls = models.EfficientNet_B0_Weights
                if not hasattr(weights_enum_cls, model_config.weights_enum):
                    raise ValueError(
                        f"Torchvision EfficientNet_B0_Weights has no member '{model_config.weights_enum}'."
                    )
                weights = getattr(weights_enum_cls, model_config.weights_enum)

            self.backbone = models.efficientnet_b0(weights=weights)
            in_features = int(self.backbone.classifier[1].in_features)
            self.backbone.classifier = nn.Sequential(
                nn.Dropout(p=float(model_config.dropout), inplace=False),
                nn.Linear(in_features, model_config.num_classes),
            )

            if model_config.freeze_backbone:
                self.freeze_backbone()

        def forward(self, x: Any) -> Any:
            """Return raw binary logits with shape ``[B, 1]``."""
            if x.ndim != 4:
                raise ValueError(f"Expected 4D input tensor [B, C, H, W], got shape {tuple(x.shape)}.")
            if x.shape[1] != self.model_config.input_channels:
                raise ValueError(
                    f"Expected {self.model_config.input_channels} input channels, got {x.shape[1]}."
                )
            return self.backbone(x)

        def freeze_backbone(self) -> dict[str, int]:
            """Freeze all convolutional feature layers; keep classifier head trainable."""
            return freeze_backbone(self)

        def unfreeze_backbone(self) -> dict[str, int]:
            """Unfreeze all backbone and classifier parameters."""
            return unfreeze_backbone(self)

        def unfreeze_last_n_blocks(self, n_blocks: int) -> dict[str, int]:
            """Fine-tune only the last ``n_blocks`` feature stages plus the classifier head."""
            return unfreeze_last_n_blocks(self, n_blocks)

        def get_gradcam_target_layer(self) -> Any:
            """Return the final convolutional feature block (``features.8``) for Grad-CAM."""
            return self.backbone.features[-1]

        def count_parameters(self) -> dict[str, int]:
            """Return total, trainable, and frozen parameter counts."""
            return count_parameters(self)

    return FractureEfficientNetB0


def build_model(
    config: dict[str, Any],
    *,
    pretrained_override: bool | None = None,
    freeze_backbone_override: bool | None = None,
    device: str | None = None,
) -> Any:
    """Build a configured ``FractureEfficientNetB0`` model from project/model YAML config.

    Args:
        config: Full project config dictionary or ``model`` section dictionary.
        pretrained_override: Optionally override ``model.pretrained`` (e.g. ``False`` for tests).
        freeze_backbone_override: Optionally override ``model.freeze_backbone``.
        device: Optional device string (``"auto"``, ``"cpu"``, ``"cuda"``, ``"mps"``).

    Returns:
        Instantiated ``FractureEfficientNetB0`` module.
    """
    base_cfg = validate_model_config(config)
    overrides: dict[str, Any] = {}
    if pretrained_override is not None:
        overrides["pretrained"] = bool(pretrained_override)
    if freeze_backbone_override is not None:
        overrides["freeze_backbone"] = bool(freeze_backbone_override)

    model_cfg = (
        ModelConfig(
            architecture=base_cfg.architecture,
            input_channels=base_cfg.input_channels,
            image_size=base_cfg.image_size,
            num_classes=base_cfg.num_classes,
            pretrained=overrides.get("pretrained", base_cfg.pretrained),
            weights_enum=base_cfg.weights_enum,
            dropout=base_cfg.dropout,
            freeze_backbone=overrides.get("freeze_backbone", base_cfg.freeze_backbone),
            unfreeze_last_n_blocks=base_cfg.unfreeze_last_n_blocks,
            target_gradcam_layer=base_cfg.target_gradcam_layer,
            checkpoint_version=base_cfg.checkpoint_version,
        ).validate()
        if overrides
        else base_cfg
    )

    model_cls = _create_efficientnet_b0_class()
    model = model_cls(model_cfg)

    if device is not None:
        model = model.to(resolve_device(device))
    return model


def save_checkpoint(
    model: Any,
    checkpoint_path: str | Path,
    config: dict[str, Any],
    *,
    optimizer: Any | None = None,
    epoch: int | None = None,
    best_metric: float | None = None,
    metadata_extra: dict[str, Any] | None = None,
) -> Path:
    """Save model weights alongside architecture, normalization, and class metadata.

    Args:
        model: ``FractureEfficientNetB0`` module to serialize.
        checkpoint_path: Destination ``.pt`` / ``.pth`` file path.
        config: Full project configuration used to build the model and preprocessing.
        optimizer: Optional optimizer whose state dict will also be stored.
        epoch: Optional epoch number.
        best_metric: Optional best validation metric score.
        metadata_extra: Optional JSON-like dictionary of additional metadata.

    Returns:
        Resolved path to the saved checkpoint file.
    """
    torch = _import_torch()
    metadata = build_checkpoint_metadata(config, extra=metadata_extra)
    metadata["parameter_counts"] = count_parameters(model)

    payload: dict[str, Any] = {
        "state_dict": model.state_dict(),
        "metadata": metadata,
    }
    if epoch is not None:
        payload["epoch"] = int(epoch)
    if best_metric is not None:
        payload["best_metric"] = float(best_metric)
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    out_path = Path(checkpoint_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return out_path.resolve()


def load_checkpoint(
    checkpoint_path: str | Path,
    *,
    device: str = "auto",
    strict: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Load a FractureLens checkpoint and validate its metadata and state dict.

    Args:
        checkpoint_path: Path to a checkpoint saved via :func:`save_checkpoint`.
        device: Target device (``"auto"``, ``"cpu"``, ``"cuda"``, ``"mps"``).
        strict: Enforce exact state-dict key matching.

    Returns:
        Tuple of ``(model, checkpoint_payload)``.

    Raises:
        FileNotFoundError: If ``checkpoint_path`` does not exist.
        ValueError: If the checkpoint structure or metadata is incompatible.
        RuntimeError: If the state dict fails to load into the constructed architecture.
    """
    torch = _import_torch()
    path = Path(checkpoint_path)
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint file not found: {path}")

    target_device = resolve_device(device)
    try:
        payload = torch.load(path, map_location=target_device, weights_only=False)
    except Exception as exc:
        raise ValueError(f"Failed to deserialize checkpoint '{path}': {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Checkpoint must be a dictionary payload, got {type(payload).__name__}.")

    for required_key in ("state_dict", "metadata"):
        if required_key not in payload:
            raise ValueError(
                f"Incompatible checkpoint '{path}': missing required key '{required_key}'."
            )

    metadata = payload["metadata"]
    if not isinstance(metadata, dict):
        raise ValueError(f"Checkpoint metadata must be a dictionary, got {type(metadata).__name__}.")

    required_meta = (
        "architecture",
        "input_channels",
        "image_size",
        "num_classes",
        "class_mapping",
        "normalization",
        "model_config",
    )
    missing_meta = [key for key in required_meta if key not in metadata]
    if missing_meta:
        raise ValueError(
            f"Incompatible checkpoint '{path}': missing metadata fields {', '.join(missing_meta)}."
        )

    model_cfg = validate_model_config({"model": metadata["model_config"]})
    model = build_model(
        {"model": model_cfg.to_dict()},
        pretrained_override=False,
    )
    try:
        model.load_state_dict(payload["state_dict"], strict=strict)
    except RuntimeError as exc:
        raise RuntimeError(f"Incompatible state_dict in checkpoint '{path}': {exc}") from exc

    model = model.to(target_device)
    return model, payload
