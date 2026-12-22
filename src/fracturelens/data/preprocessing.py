"""Deterministic preprocessing and medical-appropriate augmentations for X-ray images.

All preprocessing uses identical resize, grayscale-to-RGB conversion, and ImageNet
normalization parameters for validation, testing, and inference. Training adds only
mild geometric and photometric augmentations designed to preserve fracture anatomy.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def load_xray_rgb(image_path: str | Path) -> Image.Image:
    """Load a radiograph from disk and convert it safely to 3-channel 8-bit RGB.

    Handles standard 8-bit grayscale (``L``), RGB, RGBA, palette, and 16-bit integer
    radiographs (``I;16`` / ``I``) without losing relative dynamic range.

    Args:
        image_path: Path to the X-ray image file.

    Returns:
        A ``PIL.Image.Image`` in ``"RGB"`` mode.
    """
    path = Path(image_path)
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        if img.mode in {"I;16", "I;16B", "I;16L", "I", "F"}:
            arr = np.asarray(img, dtype=np.float32)
            vmin = float(arr.min())
            vmax = float(arr.max())
            if vmax > vmin:
                arr = (arr - vmin) / (vmax - vmin) * 255.0
            else:
                arr = np.zeros_like(arr, dtype=np.float32)
            img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
        elif img.mode == "RGBA":
            background = Image.new("RGB", img.size, (0, 0, 0))
            background.paste(img, mask=img.split()[-1])
            img = background
        return img.convert("RGB")


def preprocess_pil_to_numpy(
    image: Image.Image,
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Deterministically resize and normalize a PIL image to ``(3, H, W)`` float32.

    This NumPy/PIL implementation mirrors the Torchvision evaluation transform and is
    useful in lightweight environments or unit tests without importing PyTorch.
    """
    rgb = image.convert("RGB").resize((image_size, image_size), resample=Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    normalized = (arr - mean_arr) / std_arr
    return np.transpose(normalized, (2, 0, 1)).astype(np.float32)


def unnormalize_image(
    array_chw: np.ndarray,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> np.ndarray:
    """Convert a normalized ``(3, H, W)`` image array back to ``(H, W, 3)`` in ``[0, 1]``."""
    arr = np.transpose(np.asarray(array_chw, dtype=np.float32), (1, 2, 0))
    mean_arr = np.asarray(mean, dtype=np.float32).reshape(1, 1, 3)
    std_arr = np.asarray(std, dtype=np.float32).reshape(1, 1, 3)
    restored = arr * std_arr + mean_arr
    return np.clip(restored, 0.0, 1.0)


def _require_torchvision_transforms() -> Any:
    try:
        from torchvision import transforms  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "torchvision is required to build PyTorch image transform pipelines. "
            "Install requirements.txt or run training in Google Colab."
        ) from exc
    return transforms


def build_eval_transforms(
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
) -> Any:
    """Build deterministic validation, test, and inference transforms."""
    transforms = _require_torchvision_transforms()
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )


def build_train_transforms(
    image_size: int = 224,
    mean: Sequence[float] = IMAGENET_MEAN,
    std: Sequence[float] = IMAGENET_STD,
    rotation_degrees: float = 10.0,
    brightness_jitter: float = 0.15,
    contrast_jitter: float = 0.15,
    translate_fraction: float = 0.05,
    scale_range: tuple[float, float] = (0.92, 1.08),
    horizontal_flip: bool = False,
) -> Any:
    """Build mild, anatomy-preserving training augmentations for musculoskeletal X-rays.

    Avoids destructive transforms (vertical flips, heavy crops, cutout/erasing) that
    could obscure or remove subtle hairline fractures.
    """
    transforms = _require_torchvision_transforms()
    ops: list[Any] = [transforms.Resize((image_size, image_size))]

    if horizontal_flip:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))

    ops.extend(
        [
            transforms.RandomAffine(
                degrees=rotation_degrees,
                translate=(translate_fraction, translate_fraction),
                scale=scale_range,
                fill=0,
            ),
            transforms.ColorJitter(
                brightness=brightness_jitter,
                contrast=contrast_jitter,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=list(mean), std=list(std)),
        ]
    )
    return transforms.Compose(ops)


def build_transforms_from_config(config: dict[str, Any], is_train: bool) -> Any:
    """Build train or eval Torchvision transforms directly from the YAML config."""
    prep = config["preprocessing"]
    image_size = int(prep["image_size"])
    mean = tuple(float(v) for v in prep["mean"])
    std = tuple(float(v) for v in prep["std"])

    if not is_train:
        return build_eval_transforms(image_size=image_size, mean=mean, std=std)

    aug = prep["augmentation"]
    scale = aug["scale_range"]
    return build_train_transforms(
        image_size=image_size,
        mean=mean,
        std=std,
        rotation_degrees=float(aug["rotation_degrees"]),
        brightness_jitter=float(aug["brightness_jitter"]),
        contrast_jitter=float(aug["contrast_jitter"]),
        translate_fraction=float(aug["translate_fraction"]),
        scale_range=(float(scale[0]), float(scale[1])),
        horizontal_flip=bool(aug.get("horizontal_flip", False)),
    )
