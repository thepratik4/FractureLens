"""Model architectures and checkpoint utilities."""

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

__all__ = [
    "ModelConfig",
    "build_checkpoint_metadata",
    "build_model",
    "count_parameters",
    "count_total_parameters",
    "count_trainable_parameters",
    "freeze_backbone",
    "load_checkpoint",
    "resolve_device",
    "save_checkpoint",
    "unfreeze_backbone",
    "unfreeze_last_n_blocks",
    "validate_model_config",
]
