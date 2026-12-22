"""Read-only inspection utility for verifying a local FracAtlas dataset directory.

This module inspects the actual files present on disk without fabricating statistics
or modifying the dataset. It reports missing assets clearly so Phase 2 processing
only runs against verified structure and schema.
"""

from __future__ import annotations

import logging
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
PATIENT_ID_CANDIDATES = (
    "patient",
    "patient_id",
    "subject",
    "subject_id",
    "study",
    "study_id",
    "exam",
    "exam_id",
    "accession",
    "mrn",
)


def _count_files_by_extension(directory: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for item in directory.rglob("*"):
        if item.is_file():
            ext = item.suffix.lower() or "<no_ext>"
            counts[ext] += 1
    return dict(sorted(counts.items()))


def _find_case_insensitive(parent: Path, name: str) -> Path | None:
    target = name.lower()
    for child in parent.iterdir():
        if child.name.lower() == target:
            return child
    return None


def _detect_patient_id_columns(columns: list[str]) -> list[str]:
    matches: list[str] = []
    for col in columns:
        normalized = col.strip().lower().replace(" ", "_")
        if any(token in normalized for token in PATIENT_ID_CANDIDATES):
            matches.append(col)
    return matches


def _inspect_metadata_csv(csv_path: Path, label_column: str, image_id_column: str) -> dict[str, Any]:
    df = pd.read_csv(csv_path)
    columns = [str(c) for c in df.columns.tolist()]
    info: dict[str, Any] = {
        "path": str(csv_path),
        "row_count": int(len(df)),
        "column_count": len(columns),
        "columns": columns,
        "dtypes": {str(col): str(dtype) for col, dtype in df.dtypes.items()},
        "null_counts": {str(col): int(count) for col, count in df.isna().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "patient_or_exam_id_columns": _detect_patient_id_columns(columns),
        "has_image_id_column": image_id_column in columns,
        "has_label_column": label_column in columns,
    }

    if image_id_column in columns:
        ids = df[image_id_column].astype(str)
        info["unique_image_ids"] = int(ids.nunique(dropna=True))
        info["duplicate_image_ids"] = int(ids.duplicated().sum())

    if label_column in columns:
        vc = df[label_column].value_counts(dropna=False).to_dict()
        info["label_distribution"] = {str(k): int(v) for k, v in vc.items()}

    # Summarize binary metadata indicators (e.g., hand, leg, hip, shoulder, hardware, multiscan)
    indicator_summary: dict[str, dict[str, int]] = {}
    for col in columns:
        if col in {image_id_column, label_column}:
            continue
        unique_vals = set(df[col].dropna().unique().tolist())
        if unique_vals and unique_vals.issubset({0, 1}):
            vc = df[col].value_counts(dropna=False).to_dict()
            indicator_summary[col] = {str(k): int(v) for k, v in vc.items()}
    info["binary_indicator_columns"] = indicator_summary
    return info


def _inspect_images_dir(images_dir: Path) -> dict[str, Any]:
    subfolders: dict[str, Any] = {}
    all_image_names: Counter[str] = Counter()
    total_images = 0

    for child in sorted(images_dir.iterdir()):
        if child.is_dir():
            files = [p for p in child.rglob("*") if p.is_file()]
            img_files = [p for p in files if p.suffix.lower() in IMAGE_EXTENSIONS]
            for p in img_files:
                all_image_names[p.name] += 1
            total_images += len(img_files)
            subfolders[child.name] = {
                "total_files": len(files),
                "image_files": len(img_files),
                "extensions": _count_files_by_extension(child),
            }

    root_images = [
        p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    for p in root_images:
        all_image_names[p.name] += 1
    total_images += len(root_images)

    duplicate_filenames = sorted(name for name, count in all_image_names.items() if count > 1)
    return {
        "path": str(images_dir),
        "total_image_files": total_images,
        "root_image_files": len(root_images),
        "subfolders": subfolders,
        "duplicate_filename_count": len(duplicate_filenames),
        "sample_duplicate_filenames": duplicate_filenames[:10],
        "_all_filenames": set(all_image_names.keys()),
    }


def _inspect_annotations_dir(annotations_dir: Path) -> dict[str, Any]:
    formats: dict[str, Any] = {}
    for child in sorted(annotations_dir.iterdir()):
        if child.is_dir():
            files = [p for p in child.rglob("*") if p.is_file()]
            formats[child.name] = {
                "file_count": len(files),
                "extensions": _count_files_by_extension(child),
            }
        elif child.is_file():
            formats[child.name] = {
                "file_count": 1,
                "extensions": {child.suffix.lower() or "<no_ext>": 1},
            }
    return {"path": str(annotations_dir), "entries": formats}


def _inspect_official_splits(utilities_dir: Path) -> dict[str, Any]:
    result: dict[str, Any] = {
        "utilities_path": str(utilities_dir),
        "entries": sorted(p.name for p in utilities_dir.iterdir()),
        "split_dir": None,
        "split_files": {},
    }

    split_dir = _find_case_insensitive(utilities_dir, "Fracture Split")
    if split_dir is None or not split_dir.is_dir():
        return result

    result["split_dir"] = str(split_dir)
    for csv_file in sorted(split_dir.glob("*.csv")):
        try:
            df = pd.read_csv(csv_file)
            result["split_files"][csv_file.name] = {
                "row_count": int(len(df)),
                "columns": [str(c) for c in df.columns.tolist()],
            }
        except Exception as exc:  # pragma: no cover - defensive read guard
            result["split_files"][csv_file.name] = {"error": str(exc)}
    return result


def inspect_fracatlas(
    data_root: str | Path,
    metadata_csv: str = "dataset.csv",
    image_id_column: str = "image_id",
    label_column: str = "fractured",
) -> dict[str, Any]:
    """Inspect a local FracAtlas dataset directory and return a structured report.

    Args:
        data_root: Path to the extracted FracAtlas root directory.
        metadata_csv: Expected metadata CSV filename in ``data_root``.
        image_id_column: Column name holding image filenames/IDs.
        label_column: Column name holding the binary fracture label.

    Returns:
        JSON-serializable dictionary detailing what was actually found on disk.
    """
    root = Path(data_root)
    report: dict[str, Any] = {
        "data_root": str(root),
        "exists": root.is_dir(),
        "top_level_entries": [],
        "metadata_csv": None,
        "images": None,
        "annotations": None,
        "official_splits": None,
        "path_alignment": None,
        "leakage_warnings": [],
        "issues": [],
    }

    if not root.is_dir():
        report["issues"].append(
            f"Dataset directory not found at '{root}'. Download FracAtlas from "
            "https://figshare.com/articles/dataset/The_dataset/22363012 and extract it there."
        )
        logger.warning("Dataset directory does not exist: %s", root)
        return report

    report["top_level_entries"] = sorted(p.name for p in root.iterdir())

    # 1. Metadata CSV
    csv_path = _find_case_insensitive(root, metadata_csv)
    csv_image_ids: set[str] | None = None
    if csv_path is not None and csv_path.is_file():
        csv_info = _inspect_metadata_csv(csv_path, label_column=label_column, image_id_column=image_id_column)
        report["metadata_csv"] = csv_info
        if not csv_info["patient_or_exam_id_columns"]:
            report["leakage_warnings"].append(
                "No patient or examination identifier columns detected in dataset.csv. "
                "Image-level splitting cannot guarantee patient-level independence."
            )
        if not csv_info["has_image_id_column"]:
            report["issues"].append(
                f"Expected image ID column '{image_id_column}' not found in {csv_path.name}. "
                f"Found columns: {csv_info['columns']}"
            )
        else:
            df_ids = pd.read_csv(csv_path, usecols=[image_id_column])
            csv_image_ids = set(df_ids[image_id_column].dropna().astype(str).tolist())
        if not csv_info["has_label_column"]:
            report["issues"].append(
                f"Expected label column '{label_column}' not found in {csv_path.name}. "
                f"Found columns: {csv_info['columns']}"
            )
    else:
        report["issues"].append(f"Metadata CSV '{metadata_csv}' not found in '{root}'.")

    # 2. Images directory
    images_dir = _find_case_insensitive(root, "images")
    disk_filenames: set[str] | None = None
    if images_dir is not None and images_dir.is_dir():
        img_info = _inspect_images_dir(images_dir)
        disk_filenames = img_info.pop("_all_filenames")
        report["images"] = img_info
    else:
        report["issues"].append(f"'images/' directory not found in '{root}'.")

    # 3. Cross-check CSV image_ids against files on disk
    if csv_image_ids is not None and disk_filenames is not None:
        missing_on_disk = sorted(csv_image_ids - disk_filenames)
        unlisted_on_disk = sorted(disk_filenames - csv_image_ids)
        report["path_alignment"] = {
            "csv_unique_ids": len(csv_image_ids),
            "disk_unique_filenames": len(disk_filenames),
            "missing_on_disk_count": len(missing_on_disk),
            "sample_missing_on_disk": missing_on_disk[:10],
            "unlisted_on_disk_count": len(unlisted_on_disk),
            "sample_unlisted_on_disk": unlisted_on_disk[:10],
        }
        if missing_on_disk:
            report["issues"].append(
                f"{len(missing_on_disk)} image IDs from {metadata_csv} were not found under images/."
            )

    # 4. Annotations directory
    annotations_dir = _find_case_insensitive(root, "Annotations")
    if annotations_dir is not None and annotations_dir.is_dir():
        report["annotations"] = _inspect_annotations_dir(annotations_dir)
    else:
        report["issues"].append(f"'Annotations/' directory not found in '{root}'.")

    # 5. Utilities / official splits
    utilities_dir = _find_case_insensitive(root, "utilities") or _find_case_insensitive(root, "utility")
    if utilities_dir is not None and utilities_dir.is_dir():
        report["official_splits"] = _inspect_official_splits(utilities_dir)

    return report
