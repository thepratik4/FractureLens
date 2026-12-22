"""Unit tests for Phase 2 dataset validation, deduplication, splitting, and preprocessing."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from fracturelens.data.dataset import (
    FracAtlasDataset,
    compute_class_weights,
    compute_dhash,
    create_or_load_splits,
    detect_duplicates,
    hamming_distance,
    load_and_validate_fracatlas,
    validate_image_file,
)
from fracturelens.data.preprocessing import (
    IMAGENET_MEAN,
    IMAGENET_STD,
    load_xray_rgb,
    preprocess_pil_to_numpy,
    unnormalize_image,
)

TORCH_AVAILABLE = importlib.util.find_spec("torch") is not None
TORCHVISION_AVAILABLE = importlib.util.find_spec("torchvision") is not None


def _make_xray_image(path: Path, seed: int, mode: str = "L", size: tuple[int, int] = (64, 64)) -> None:
    rng = np.random.default_rng(seed)
    arr = rng.integers(20, 235, size=(size[1], size[0]), dtype=np.uint8)
    # Add a strong gradient band so perceptual hashes vary meaningfully by seed
    arr[:, : size[0] // 2] = np.clip(arr[:, : size[0] // 2] + (seed % 50), 0, 255)
    img = Image.fromarray(arr, mode="L").convert(mode)
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path)


def _build_synthetic_fracatlas(root: Path, include_official_splits: bool = False) -> Path:
    frac_dir = root / "images" / "Fractured"
    non_dir = root / "images" / "Non-fractured"
    yolo_dir = root / "Annotations" / "YOLO"
    voc_dir = root / "Annotations" / "PASCAL VOC"
    frac_dir.mkdir(parents=True)
    non_dir.mkdir(parents=True)
    yolo_dir.mkdir(parents=True)
    voc_dir.mkdir(parents=True)

    rows: list[dict[str, object]] = []
    # 10 fractured, 20 non-fractured valid images
    for i in range(10):
        name = f"FRAC_{i:03d}.png"
        _make_xray_image(frac_dir / name, seed=100 + i * 7, mode="L")
        (yolo_dir / f"FRAC_{i:03d}.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (voc_dir / f"FRAC_{i:03d}.xml").write_text("<annotation/>", encoding="utf-8")
        rows.append({"image_id": name, "hand": 1, "leg": 0, "fractured": 1})

    for i in range(20):
        name = f"NORM_{i:03d}.png"
        _make_xray_image(non_dir / name, seed=300 + i * 11, mode="L")
        rows.append({"image_id": name, "hand": 0, "leg": 1, "fractured": 0})

    # 1 corrupt image
    (non_dir / "CORRUPT_001.png").write_bytes(b"not-a-valid-png-payload")
    rows.append({"image_id": "CORRUPT_001.png", "hand": 1, "leg": 0, "fractured": 0})

    # 1 missing image
    rows.append({"image_id": "MISSING_001.png", "hand": 0, "leg": 1, "fractured": 0})

    pd.DataFrame(rows).to_csv(root / "dataset.csv", index=False)

    if include_official_splits:
        split_dir = root / "utilities" / "Fracture Split"
        split_dir.mkdir(parents=True)
        pd.DataFrame({"image_id": [f"FRAC_{i:03d}.png" for i in range(6)] + [f"NORM_{i:03d}.png" for i in range(12)]}).to_csv(
            split_dir / "train.csv", index=False
        )
        pd.DataFrame({"image_id": [f"FRAC_{i:03d}.png" for i in range(6, 8)] + [f"NORM_{i:03d}.png" for i in range(12, 16)]}).to_csv(
            split_dir / "valid.csv", index=False
        )
        pd.DataFrame({"image_id": [f"FRAC_{i:03d}.png" for i in range(8, 10)] + [f"NORM_{i:03d}.png" for i in range(16, 20)]}).to_csv(
            split_dir / "test.csv", index=False
        )
    return root


def test_load_xray_rgb_converts_grayscale_and_16bit(tmp_path: Path) -> None:
    gray_path = tmp_path / "gray.png"
    _make_xray_image(gray_path, seed=1, mode="L")
    rgb = load_xray_rgb(gray_path)
    assert rgb.mode == "RGB"
    arr = np.asarray(rgb)
    assert arr.shape == (64, 64, 3)
    assert np.array_equal(arr[:, :, 0], arr[:, :, 1])

    u16_path = tmp_path / "u16.png"
    u16_arr = (np.linspace(1000, 45000, 64 * 64, dtype=np.uint16)).reshape(64, 64)
    Image.fromarray(u16_arr).save(u16_path)
    rgb16 = load_xray_rgb(u16_path)
    assert rgb16.mode == "RGB"
    arr16 = np.asarray(rgb16)
    assert arr16.min() == 0
    assert arr16.max() == 255


def test_preprocess_and_unnormalize_roundtrip(tmp_path: Path) -> None:
    img_path = tmp_path / "sample.png"
    _make_xray_image(img_path, seed=42, mode="L", size=(100, 80))
    rgb = load_xray_rgb(img_path)
    tensor_np = preprocess_pil_to_numpy(rgb, image_size=224, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    assert tensor_np.shape == (3, 224, 224)
    assert tensor_np.dtype == np.float32
    restored = unnormalize_image(tensor_np, mean=IMAGENET_MEAN, std=IMAGENET_STD)
    assert restored.shape == (224, 224, 3)
    assert 0.0 <= restored.min() <= restored.max() <= 1.0


def test_validate_image_file_catches_corrupt_and_empty(tmp_path: Path) -> None:
    empty = tmp_path / "empty.jpg"
    empty.write_bytes(b"")
    ok, err, size = validate_image_file(empty)
    assert ok is False
    assert err is not None
    assert size is None

    bad = tmp_path / "bad.png"
    bad.write_bytes(b"corrupt")
    ok, err, size = validate_image_file(bad)
    assert ok is False
    assert err is not None
    assert size is None


def test_duplicate_and_near_duplicate_detection(tmp_path: Path) -> None:
    a = tmp_path / "a.png"
    b = tmp_path / "b.png"
    c = tmp_path / "c.png"

    # Build a crisp gradient image so dHash is meaningful
    grad = np.tile(np.linspace(0, 255, 64, dtype=np.uint8), (64, 1))
    Image.fromarray(grad, mode="L").save(a)
    b.write_bytes(a.read_bytes())  # exact duplicate of a

    # Slight brightness shift -> near duplicate of a (very low dHash Hamming distance)
    grad_shift = np.clip(grad.astype(np.int16) + 5, 0, 255).astype(np.uint8)
    Image.fromarray(grad_shift, mode="L").save(c)

    assert hamming_distance(compute_dhash(a), compute_dhash(c)) <= 4

    df = pd.DataFrame(
        [
            {"image_id": "a.png", "image_path": str(a)},
            {"image_id": "b.png", "image_path": str(b)},
            {"image_id": "c.png", "image_path": str(c)},
        ]
    )
    report = detect_duplicates(df, near_dup_threshold=4)
    assert report["exact_duplicate_group_count"] == 1
    assert report["exact_duplicate_groups"] == [["a.png", "b.png"]]
    assert report["near_duplicate_pair_count"] == 1
    assert report["near_duplicate_pairs"][0]["image_id_a"] == "a.png"
    assert report["near_duplicate_pairs"][0]["image_id_b"] == "c.png"


def test_load_validate_and_stratified_split_fallback(tmp_path: Path) -> None:
    root = _build_synthetic_fracatlas(tmp_path / "FracAtlas", include_official_splits=False)
    valid_df, summary, _dup = load_and_validate_fracatlas(root, check_duplicates=True)

    assert summary["raw_csv_rows"] == 32
    assert summary["valid_images"] == 30
    assert summary["corrupt_images_count"] == 1
    assert summary["missing_images_count"] == 1
    assert summary["annotated_images_count"] == 10
    assert summary["patient_level_independence_guaranteed"] is False
    assert any("patient-level independence" in w for w in summary["leakage_warnings"])
    assert summary["class_balance"]["num_positive"] == 10
    assert summary["class_balance"]["num_negative"] == 20
    assert summary["class_balance"]["bce_pos_weight"] == 2.0

    train_df, val_df, test_df, meta = create_or_load_splits(
        valid_df=valid_df,
        data_root=root,
        use_official_splits_if_valid=True,
        train_ratio=0.70,
        val_ratio=0.15,
        test_ratio=0.15,
        seed=42,
    )
    assert meta["strategy"] == "stratified_image_level_split"
    assert len(train_df) + len(val_df) + len(test_df) == 30
    assert set(train_df["image_id"]).isdisjoint(val_df["image_id"])
    assert set(train_df["image_id"]).isdisjoint(test_df["image_id"])
    assert set(val_df["image_id"]).isdisjoint(test_df["image_id"])


def test_official_splits_are_used_when_valid(tmp_path: Path) -> None:
    root = _build_synthetic_fracatlas(tmp_path / "FracAtlas", include_official_splits=True)
    valid_df, _summary, _dup = load_and_validate_fracatlas(root, check_duplicates=False)
    train_df, val_df, test_df, meta = create_or_load_splits(
        valid_df=valid_df,
        data_root=root,
        use_official_splits_if_valid=True,
    )
    assert meta["strategy"] == "official_fracatlas_split"
    assert (len(train_df), len(val_df), len(test_df)) == (18, 6, 6)


def test_grouped_split_keeps_patients_disjoint(tmp_path: Path) -> None:
    rows = []
    for p in range(15):
        for v in range(3):
            rows.append(
                {
                    "image_id": f"P{p}_V{v}.png",
                    "patient_id": f"P{p}",
                    "label": 1 if p < 6 else 0,
                }
            )
    df = pd.DataFrame(rows)
    train_df, val_df, test_df, meta = create_or_load_splits(
        valid_df=df,
        data_root=tmp_path,
        use_official_splits_if_valid=False,
        group_column="patient_id",
        seed=42,
    )
    assert meta["strategy"] == "stratified_group_split"
    assert meta["patient_level_independence_guaranteed"] is True
    assert set(train_df["patient_id"]).isdisjoint(val_df["patient_id"])
    assert set(train_df["patient_id"]).isdisjoint(test_df["patient_id"])
    assert set(val_df["patient_id"]).isdisjoint(test_df["patient_id"])


def test_compute_class_weights_validation() -> None:
    weights = compute_class_weights([0, 0, 0, 0, 1])
    assert weights["bce_pos_weight"] == 4.0
    assert weights["imbalance_ratio_neg_to_pos"] == 4.0

    with pytest.raises(ValueError, match="empty"):
        compute_class_weights([])
    with pytest.raises(ValueError, match="Both classes"):
        compute_class_weights([0, 0, 0])


def test_fracatlas_dataset_returns_rgb_and_metadata(tmp_path: Path) -> None:
    root = _build_synthetic_fracatlas(tmp_path / "FracAtlas")
    valid_df, _summary, _dup = load_and_validate_fracatlas(root, check_duplicates=False)
    ds = FracAtlasDataset(valid_df, transform=None, return_metadata=True)
    assert len(ds) == 30
    img, label, meta = ds[0]
    assert img.mode == "RGB"
    assert float(label) in (0.0, 1.0)
    assert "image_id" in meta
    assert "voc_xml_path" in meta


@pytest.mark.skipif(
    not (TORCH_AVAILABLE and TORCHVISION_AVAILABLE),
    reason="torch/torchvision not installed in local environment",
)
def test_torchvision_transforms_and_sampler(tmp_path: Path) -> None:
    from fracturelens.data.dataset import build_weighted_sampler
    from fracturelens.data.preprocessing import build_eval_transforms, build_train_transforms

    img_path = tmp_path / "sample.png"
    _make_xray_image(img_path, seed=7, mode="L")
    df = pd.DataFrame([{"image_id": "sample.png", "image_path": str(img_path), "label": 1}])

    eval_tf = build_eval_transforms(224)
    train_tf = build_train_transforms(224)
    ds_eval = FracAtlasDataset(df, transform=eval_tf)
    ds_train = FracAtlasDataset(df, transform=train_tf)

    x_eval, y_eval = ds_eval[0]
    x_train, _ = ds_train[0]
    assert tuple(x_eval.shape) == (3, 224, 224)
    assert tuple(x_train.shape) == (3, 224, 224)
    assert float(y_eval) == 1.0

    sampler = build_weighted_sampler([0, 0, 0, 1])
    assert sampler.num_samples == 4
