"""FracAtlas dataset parsing, validation, duplicate detection, splitting, and PyTorch loader."""

from __future__ import annotations

import hashlib
import logging
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image, UnidentifiedImageError
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from fracturelens.data.preprocessing import load_xray_rgb
from fracturelens.utils.dataset_inspector import IMAGE_EXTENSIONS, PATIENT_ID_CANDIDATES

logger = logging.getLogger(__name__)


def _find_case_insensitive(parent: Path, name: str) -> Path | None:
    if not parent.is_dir():
        return None
    target = name.lower()
    for child in parent.iterdir():
        if child.name.lower() == target:
            return child
    return None


def _detect_group_column(columns: list[str]) -> str | None:
    for col in columns:
        normalized = col.strip().lower().replace(" ", "_")
        if any(token in normalized for token in PATIENT_ID_CANDIDATES):
            return col
    return None


def compute_sha256(file_path: str | Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest of a file for exact duplicate detection."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def compute_dhash(image_path: str | Path, hash_size: int = 8) -> int:
    """Compute a 64-bit difference perceptual hash (dHash) for near-duplicate checks."""
    with Image.open(image_path) as img:
        gray = img.convert("L").resize(
            (hash_size + 1, hash_size), resample=Image.Resampling.BILINEAR
        )
        pixels = np.asarray(gray, dtype=np.int16)
    diff = pixels[:, 1:] > pixels[:, :-1]
    value = 0
    for bit in diff.flatten():
        value = (value << 1) | int(bool(bit))
    return value


def hamming_distance(hash_a: int, hash_b: int) -> int:
    """Return bit-level Hamming distance between two integer perceptual hashes."""
    return (hash_a ^ hash_b).bit_count()


def validate_image_file(image_path: str | Path) -> tuple[bool, str | None, tuple[int, int] | None]:
    """Validate that an image file can be opened and fully decoded.

    Returns:
        Tuple of ``(is_valid, error_message, (width, height))``.
    """
    path = Path(image_path)
    if not path.is_file():
        return False, "File does not exist", None
    if path.stat().st_size == 0:
        return False, "Empty file (0 bytes)", None
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            size = (int(img.width), int(img.height))
        return True, None, size
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        return False, f"{type(exc).__name__}: {exc}", None


def index_image_files(images_dir: Path) -> dict[str, list[Path]]:
    """Map image filename (case-sensitive and lower-case stem lookup) to file paths."""
    by_name: dict[str, list[Path]] = defaultdict(list)
    if not images_dir.is_dir():
        return {}
    for item in sorted(images_dir.rglob("*")):
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
            by_name[item.name].append(item)
    return dict(by_name)


def index_annotations(annotations_dir: Path | None) -> dict[str, dict[str, str]]:
    """Index available FracAtlas annotation files keyed by image stem.

    Supports PASCAL VOC XML files, YOLO TXT files, and records COCO/VGG JSON paths
    when present at the folder level.
    """
    index: dict[str, dict[str, str]] = defaultdict(dict)
    if annotations_dir is None or not annotations_dir.is_dir():
        return {}

    for child in sorted(annotations_dir.iterdir()):
        if not child.is_dir():
            continue
        folder_key = child.name.lower().replace(" ", "_")
        if "voc" in folder_key:
            for xml_file in sorted(child.rglob("*.xml")):
                index[xml_file.stem]["voc_xml"] = str(xml_file)
        elif "yolo" in folder_key:
            for txt_file in sorted(child.rglob("*.txt")):
                if txt_file.name.lower() == "classes.txt":
                    continue
                index[txt_file.stem]["yolo_txt"] = str(txt_file)
    return dict(index)


def detect_duplicates(
    df: pd.DataFrame,
    path_column: str = "image_path",
    near_dup_threshold: int = 4,
) -> dict[str, Any]:
    """Detect exact duplicates (SHA-256) and near-duplicates (dHash Hamming distance).

    Args:
        df: Validated dataframe containing ``image_id`` and ``image_path``.
        path_column: Column holding local image paths.
        near_dup_threshold: Maximum Hamming distance (bits) flagged as near-duplicate.

    Returns:
        Dictionary with exact duplicate groups and near-duplicate pairs.
    """
    sha_groups: dict[str, list[str]] = defaultdict(list)
    dhash_map: dict[str, int] = {}

    for row in df.itertuples(index=False):
        image_id = str(row.image_id)
        img_path = Path(getattr(row, path_column))
        sha_groups[compute_sha256(img_path)].append(image_id)
        dhash_map[image_id] = compute_dhash(img_path)

    exact_groups = [sorted(ids) for ids in sha_groups.values() if len(ids) > 1]
    exact_groups.sort()

    # Keep one representative per exact-hash group so identical files are not
    # double-counted as near-duplicate pairs.
    reps: list[tuple[str, int]] = [
        (sorted(ids)[0], dhash_map[sorted(ids)[0]]) for ids in sha_groups.values()
    ]
    reps.sort(key=lambda pair: pair[0])

    near_pairs: list[dict[str, Any]] = []
    for i in range(len(reps)):
        id_a, hash_a = reps[i]
        for j in range(i + 1, len(reps)):
            id_b, hash_b = reps[j]
            dist = hamming_distance(hash_a, hash_b)
            if dist <= near_dup_threshold:
                near_pairs.append(
                    {
                        "image_id_a": id_a,
                        "image_id_b": id_b,
                        "hamming_distance": dist,
                    }
                )

    return {
        "exact_duplicate_group_count": len(exact_groups),
        "exact_duplicate_extra_files": sum(len(g) - 1 for g in exact_groups),
        "exact_duplicate_groups": exact_groups,
        "near_duplicate_threshold_bits": near_dup_threshold,
        "near_duplicate_pair_count": len(near_pairs),
        "near_duplicate_pairs": near_pairs[:200],
    }


def compute_class_weights(labels: list[int] | np.ndarray | pd.Series) -> dict[str, Any]:
    """Compute binary class counts, imbalance ratio, and BCE ``pos_weight``."""
    arr = np.asarray(labels, dtype=np.int64)
    if arr.size == 0:
        raise ValueError("Cannot compute class weights on an empty label array.")

    num_pos = int((arr == 1).sum())
    num_neg = int((arr == 0).sum())
    if num_pos == 0 or num_neg == 0:
        raise ValueError(
            f"Both classes must be present to compute weights (got neg={num_neg}, pos={num_pos})."
        )

    pos_weight = float(num_neg / num_pos)
    return {
        "num_total": int(arr.size),
        "num_negative": num_neg,
        "num_positive": num_pos,
        "positive_rate": round(num_pos / float(arr.size), 6),
        "imbalance_ratio_neg_to_pos": round(pos_weight, 4),
        "bce_pos_weight": round(pos_weight, 6),
        "class_weights": {
            "0": round(float(arr.size) / (2.0 * num_neg), 6),
            "1": round(float(arr.size) / (2.0 * num_pos), 6),
        },
    }


def build_weighted_sampler(labels: list[int] | np.ndarray | pd.Series) -> Any:
    """Build a PyTorch ``WeightedRandomSampler`` inversely proportional to class frequency."""
    try:
        import torch  # type: ignore[import-not-found]
        from torch.utils.data import WeightedRandomSampler  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("PyTorch is required to construct a WeightedRandomSampler.") from exc

    arr = np.asarray(labels, dtype=np.int64)
    info = compute_class_weights(arr)
    w0 = info["class_weights"]["0"]
    w1 = info["class_weights"]["1"]
    sample_weights = np.where(arr == 1, w1, w0).astype(np.float64)
    return WeightedRandomSampler(
        weights=torch.from_numpy(sample_weights),
        num_samples=len(sample_weights),
        replacement=True,
    )


def load_and_validate_fracatlas(
    data_root: str | Path,
    metadata_csv: str = "dataset.csv",
    image_id_column: str = "image_id",
    label_column: str = "fractured",
    near_dup_threshold: int = 4,
    check_duplicates: bool = True,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, Any]]:
    """Parse FracAtlas metadata, validate image files, index annotations, and check duplicates.

    Returns:
        Tuple of ``(valid_dataframe, summary_dict, duplicate_report_dict)``.
    """
    root = Path(data_root)
    if not root.is_dir():
        raise FileNotFoundError(
            f"FracAtlas directory not found at '{root}'. See data/README.md for setup instructions."
        )

    csv_path = _find_case_insensitive(root, metadata_csv)
    if csv_path is None or not csv_path.is_file():
        raise FileNotFoundError(f"Metadata file '{metadata_csv}' not found in '{root}'.")

    images_dir = _find_case_insensitive(root, "images")
    if images_dir is None or not images_dir.is_dir():
        raise FileNotFoundError(f"'images/' directory not found in '{root}'.")

    annotations_dir = _find_case_insensitive(root, "Annotations")
    ann_index = index_annotations(annotations_dir)
    image_lookup = index_image_files(images_dir)

    raw_df = pd.read_csv(csv_path)
    if image_id_column not in raw_df.columns:
        raise ValueError(
            f"Column '{image_id_column}' not found in {csv_path.name}. "
            f"Available columns: {list(raw_df.columns)}"
        )
    if label_column not in raw_df.columns:
        raise ValueError(
            f"Column '{label_column}' not found in {csv_path.name}. "
            f"Available columns: {list(raw_df.columns)}"
        )

    group_col = _detect_group_column([str(c) for c in raw_df.columns])
    leakage_warnings: list[str] = []
    if group_col is None:
        msg = (
            "No patient or examination identifier column found in dataset.csv. "
            "Image-level splitting cannot guarantee patient-level independence."
        )
        leakage_warnings.append(msg)
        logger.warning(msg)

    records: list[dict[str, Any]] = []
    missing_rows: list[str] = []
    corrupt_rows: list[dict[str, str]] = []
    invalid_label_rows: list[dict[str, Any]] = []
    ambiguous_path_rows: list[str] = []

    for row in raw_df.to_dict(orient="records"):
        image_id = str(row[image_id_column]).strip()
        raw_label = row[label_column]

        try:
            label_int = int(raw_label)
            if label_int not in (0, 1):
                raise ValueError("label must be 0 or 1")
        except (TypeError, ValueError):
            invalid_label_rows.append({"image_id": image_id, "raw_label": str(raw_label)})
            continue

        matches = image_lookup.get(image_id, [])
        if not matches:
            missing_rows.append(image_id)
            continue
        if len(matches) > 1:
            ambiguous_path_rows.append(image_id)
            # Pick deterministically by sorted path while flagging ambiguity
            matches = sorted(matches)

        img_path = matches[0]
        is_valid, err, size = validate_image_file(img_path)
        if not is_valid:
            corrupt_rows.append({"image_id": image_id, "path": str(img_path), "error": str(err)})
            continue

        stem = Path(image_id).stem
        ann = ann_index.get(stem, {})
        record = dict(row)
        record["image_id"] = image_id
        record["label"] = label_int
        record["image_path"] = str(img_path)
        record["width"] = size[0] if size else None
        record["height"] = size[1] if size else None
        record["voc_xml_path"] = ann.get("voc_xml", "")
        record["yolo_txt_path"] = ann.get("yolo_txt", "")
        record["has_annotation"] = bool(ann)
        records.append(record)

    valid_df = pd.DataFrame(records)
    if valid_df.empty:
        raise ValueError("No valid images remained after dataset validation.")

    duplicate_report: dict[str, Any] = {
        "exact_duplicate_group_count": 0,
        "exact_duplicate_extra_files": 0,
        "exact_duplicate_groups": [],
        "near_duplicate_threshold_bits": near_dup_threshold,
        "near_duplicate_pair_count": 0,
        "near_duplicate_pairs": [],
    }
    if check_duplicates:
        duplicate_report = detect_duplicates(
            valid_df,
            path_column="image_path",
            near_dup_threshold=near_dup_threshold,
        )
        if duplicate_report["exact_duplicate_group_count"] > 0:
            leakage_warnings.append(
                f"Detected {duplicate_report['exact_duplicate_group_count']} exact duplicate "
                "image groups; deduplicate or keep groups in the same split."
            )
        if duplicate_report["near_duplicate_pair_count"] > 0:
            leakage_warnings.append(
                f"Detected {duplicate_report['near_duplicate_pair_count']} near-duplicate "
                f"image pairs (dHash <= {near_dup_threshold} bits)."
            )

    # Summarize anatomical / hardware indicator columns if present
    region_breakdown: dict[str, dict[str, int]] = {}
    for col in ("hand", "leg", "hip", "shoulder", "hardware", "multiscan", "mixed"):
        if col in valid_df.columns:
            col_vals = pd.to_numeric(valid_df[col], errors="coerce").fillna(0).astype(int)
            pos_mask = col_vals == 1
            region_breakdown[col] = {
                "total": int(pos_mask.sum()),
                "fractured": int((pos_mask & (valid_df["label"] == 1)).sum()),
                "non_fractured": int((pos_mask & (valid_df["label"] == 0)).sum()),
            }

    class_stats = compute_class_weights(valid_df["label"])
    summary: dict[str, Any] = {
        "data_root": str(root),
        "raw_csv_rows": int(len(raw_df)),
        "valid_images": int(len(valid_df)),
        "missing_images_count": len(missing_rows),
        "sample_missing_images": missing_rows[:20],
        "corrupt_images_count": len(corrupt_rows),
        "corrupt_images": corrupt_rows[:50],
        "invalid_label_rows_count": len(invalid_label_rows),
        "ambiguous_duplicate_filename_count": len(ambiguous_path_rows),
        "annotated_images_count": int(valid_df["has_annotation"].sum()),
        "group_column_detected": group_col,
        "patient_level_independence_guaranteed": group_col is not None,
        "class_balance": class_stats,
        "metadata_breakdown": region_breakdown,
        "exact_duplicate_groups": duplicate_report["exact_duplicate_group_count"],
        "near_duplicate_pairs": duplicate_report["near_duplicate_pair_count"],
        "leakage_warnings": leakage_warnings,
    }
    return valid_df, summary, duplicate_report


def _summarize_split_labels(labels: pd.Series) -> dict[str, Any]:
    arr = np.asarray(labels, dtype=np.int64)
    num_pos = int((arr == 1).sum())
    num_neg = int((arr == 0).sum())
    if num_pos > 0 and num_neg > 0:
        return compute_class_weights(arr)
    return {
        "num_total": int(arr.size),
        "num_negative": num_neg,
        "num_positive": num_pos,
        "positive_rate": round(num_pos / float(max(arr.size, 1)), 6),
        "bce_pos_weight": None,
    }


def _load_official_splits(
    data_root: Path,
    valid_df: pd.DataFrame,
    official_split_dir: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    split_dir = data_root / official_split_dir
    if not split_dir.is_dir():
        return None

    candidate_names = {
        "train": ["train.csv"],
        "val": ["valid.csv", "val.csv", "validation.csv"],
        "test": ["test.csv"],
    }
    found: dict[str, Path] = {}
    for split_key, names in candidate_names.items():
        for name in names:
            p = _find_case_insensitive(split_dir, name)
            if p is not None and p.is_file():
                found[split_key] = p
                break

    if set(found.keys()) != {"train", "val", "test"}:
        return None

    split_dfs: dict[str, pd.DataFrame] = {}
    id_sets: dict[str, set[str]] = {}
    valid_lookup = set(valid_df["image_id"].astype(str).tolist())

    for split_key, path in found.items():
        sdf = pd.read_csv(path)
        id_col = "image_id" if "image_id" in sdf.columns else str(sdf.columns[0])
        ids = {str(v).strip() for v in sdf[id_col].dropna().tolist()}
        matched_ids = ids & valid_lookup
        if not matched_ids:
            logger.warning("Official split %s matched 0 valid images; ignoring.", path)
            return None
        id_sets[split_key] = matched_ids
        split_dfs[split_key] = valid_df[valid_df["image_id"].isin(matched_ids)].copy()

    # Check zero overlap across official splits
    if (
        (id_sets["train"] & id_sets["val"])
        or (id_sets["train"] & id_sets["test"])
        or (id_sets["val"] & id_sets["test"])
    ):
        logger.warning("Official splits contain overlapping image IDs; falling back to fresh split.")
        return None

    return split_dfs["train"], split_dfs["val"], split_dfs["test"]


def create_or_load_splits(
    valid_df: pd.DataFrame,
    data_root: str | Path,
    official_split_dir: str = "utilities/Fracture Split",
    use_official_splits_if_valid: bool = True,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
    group_column: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Use validated official FracAtlas splits or create deterministic stratified splits.

    If ``group_column`` is provided, performs grouped stratified splitting so no
    patient/exam appears across splits.
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if not np.isclose(total_ratio, 1.0, atol=1e-6):
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}.")

    root = Path(data_root)
    if use_official_splits_if_valid:
        official = _load_official_splits(root, valid_df, official_split_dir=official_split_dir)
        if official is not None:
            train_df, val_df, test_df = official
            meta = {
                "strategy": "official_fracatlas_split",
                "source_dir": str(root / official_split_dir),
                "patient_level_independence_guaranteed": group_column is not None,
                "counts": {
                    "train": int(len(train_df)),
                    "val": int(len(val_df)),
                    "test": int(len(test_df)),
                },
            }
            return train_df, val_df, test_df, meta

    if group_column is not None and group_column in valid_df.columns:
        groups = valid_df[group_column].astype(str).to_numpy()
        labels = valid_df["label"].to_numpy()
        sgkf = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=seed)
        train_idx, holdout_idx = next(sgkf.split(valid_df, labels, groups))
        holdout_df = valid_df.iloc[holdout_idx].copy().reset_index(drop=True)
        train_df = valid_df.iloc[train_idx].copy().reset_index(drop=True)

        sgkf_inner = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
        val_rel, test_rel = next(
            sgkf_inner.split(
                holdout_df,
                holdout_df["label"].to_numpy(),
                holdout_df[group_column].astype(str).to_numpy(),
            )
        )
        val_df = holdout_df.iloc[val_rel].copy().reset_index(drop=True)
        test_df = holdout_df.iloc[test_rel].copy().reset_index(drop=True)
        strategy = "stratified_group_split"
    else:
        holdout_ratio = val_ratio + test_ratio
        train_df, holdout_df = train_test_split(
            valid_df,
            test_size=holdout_ratio,
            stratify=valid_df["label"],
            random_state=seed,
        )
        relative_test_ratio = test_ratio / holdout_ratio
        val_df, test_df = train_test_split(
            holdout_df,
            test_size=relative_test_ratio,
            stratify=holdout_df["label"],
            random_state=seed,
        )
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        strategy = "stratified_image_level_split"

    # Defensive assertion against accidental overlap
    train_ids = set(train_df["image_id"].astype(str))
    val_ids = set(val_df["image_id"].astype(str))
    test_ids = set(test_df["image_id"].astype(str))
    assert not (train_ids & val_ids), "Overlap detected between train and val splits."
    assert not (train_ids & test_ids), "Overlap detected between train and test splits."
    assert not (val_ids & test_ids), "Overlap detected between val and test splits."

    meta = {
        "strategy": strategy,
        "seed": seed,
        "requested_ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "patient_level_independence_guaranteed": group_column is not None,
        "counts": {
            "train": int(len(train_df)),
            "val": int(len(val_df)),
            "test": int(len(test_df)),
        },
        "class_balance": {
            "train": _summarize_split_labels(train_df["label"]),
            "val": _summarize_split_labels(val_df["label"]),
            "test": _summarize_split_labels(test_df["label"]),
        },
    }
    return train_df, val_df, test_df, meta


def save_class_distribution_plot(summary: dict[str, Any], output_path: str | Path) -> Path:
    """Save a Matplotlib figure visualizing class and metadata region distributions."""
    try:
        import matplotlib  # type: ignore[import-not-found]

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("matplotlib is required to generate dataset distribution plots.") from exc

    balance = summary["class_balance"]
    breakdown = summary.get("metadata_breakdown", {})
    n_cols = 2 if breakdown else 1

    fig, axes = plt.subplots(1, n_cols, figsize=(6 * n_cols, 4.5))
    if n_cols == 1:
        axes = [axes]

    ax0 = axes[0]
    classes = ["No fracture (0)", "Fracture (1)"]
    counts = [balance["num_negative"], balance["num_positive"]]
    bars = ax0.bar(classes, counts, color=["#3B6E8C", "#C85A32"])
    ax0.set_title("FracAtlas Binary Class Distribution")
    ax0.set_ylabel("Image Count")
    for bar, count in zip(bars, counts, strict=True):
        pct = 100.0 * count / max(balance["num_total"], 1)
        ax0.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{count}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    if breakdown:
        ax1 = axes[1]
        labels = list(breakdown.keys())
        neg_vals = [breakdown[k]["non_fractured"] for k in labels]
        pos_vals = [breakdown[k]["fractured"] for k in labels]
        x = np.arange(len(labels))
        ax1.bar(x, neg_vals, label="No fracture", color="#3B6E8C")
        ax1.bar(x, pos_vals, bottom=neg_vals, label="Fracture", color="#C85A32")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels, rotation=25, ha="right")
        ax1.set_title("Counts by Anatomical Region / Attribute")
        ax1.set_ylabel("Image Count")
        ax1.legend()

    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


class FracAtlasDataset:
    """PyTorch-compatible dataset for FracAtlas binary fracture classification."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        transform: Any | None = None,
        return_metadata: bool = False,
    ) -> None:
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform
        self.return_metadata = return_metadata

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Any:
        row = self.df.iloc[index]
        image = load_xray_rgb(row["image_path"])
        if self.transform is not None:
            image = self.transform(image)

        label_float = float(row["label"])
        try:
            import torch  # type: ignore[import-not-found]

            label: Any = torch.tensor(label_float, dtype=torch.float32)
        except ImportError:
            label = label_float

        if not self.return_metadata:
            return image, label

        metadata = {
            "image_id": str(row["image_id"]),
            "image_path": str(row["image_path"]),
            "voc_xml_path": str(row.get("voc_xml_path", "")),
            "yolo_txt_path": str(row.get("yolo_txt_path", "")),
        }
        return image, label, metadata
