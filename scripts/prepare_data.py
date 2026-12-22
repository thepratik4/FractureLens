"""CLI entry point for Phase 2 FracAtlas dataset preparation and splitting."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fracturelens.data.dataset import (
    create_or_load_splits,
    load_and_validate_fracatlas,
    save_class_distribution_plot,
)
from fracturelens.utils.config import load_config, resolve_path
from fracturelens.utils.reproducibility import configure_logging, set_global_seed


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for FracAtlas preparation."""
    parser = argparse.ArgumentParser(
        description="Validate FracAtlas, detect corrupt/duplicate images, create splits, and summarize."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override paths.data_root from config.",
    )
    parser.add_argument(
        "--splits-dir",
        type=Path,
        default=None,
        help="Override paths.splits_dir from config.",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=None,
        help="Override paths.reports_dir from config.",
    )
    parser.add_argument(
        "--near-dup-threshold",
        type=int,
        default=4,
        help="Maximum dHash Hamming distance (bits) flagged as near-duplicate.",
    )
    parser.add_argument(
        "--skip-duplicates",
        action="store_true",
        help="Skip SHA-256 and perceptual dHash duplicate checks.",
    )
    parser.add_argument(
        "--skip-plot",
        action="store_true",
        help="Skip generating the class distribution plot.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute Phase 2 dataset preparation pipeline."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    logger = configure_logging(
        level=config["logging"]["level"],
        json_format=config["logging"]["json_format"],
    )
    seed = int(config["training"]["seed"])
    set_global_seed(seed)

    data_root = (
        args.data_root
        if args.data_root is not None
        else resolve_path(config["paths"]["data_root"])
    )
    splits_dir = (
        args.splits_dir
        if args.splits_dir is not None
        else resolve_path(config["paths"]["splits_dir"])
    )
    reports_dir = (
        args.reports_dir
        if args.reports_dir is not None
        else resolve_path(config["paths"]["reports_dir"])
    )

    ds_cfg = config["dataset"]
    ratios = ds_cfg["split_ratios"]

    logger.info("Validating FracAtlas dataset at %s", data_root)
    valid_df, summary, dup_report = load_and_validate_fracatlas(
        data_root=data_root,
        metadata_csv=ds_cfg["metadata_csv"],
        image_id_column=ds_cfg["image_id_column"],
        label_column=ds_cfg["label_column"],
        near_dup_threshold=args.near_dup_threshold,
        check_duplicates=not args.skip_duplicates,
    )

    train_df, val_df, test_df, split_meta = create_or_load_splits(
        valid_df=valid_df,
        data_root=data_root,
        official_split_dir=ds_cfg["official_split_dir"],
        use_official_splits_if_valid=bool(ds_cfg["use_official_splits_if_valid"]),
        train_ratio=float(ratios["train"]),
        val_ratio=float(ratios["val"]),
        test_ratio=float(ratios["test"]),
        seed=seed,
        group_column=summary["group_column_detected"],
    )
    summary["splits"] = split_meta

    splits_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(splits_dir / "train.csv", index=False)
    val_df.to_csv(splits_dir / "val.csv", index=False)
    test_df.to_csv(splits_dir / "test.csv", index=False)

    summary_path = reports_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    dup_path = reports_dir / "duplicates.json"
    dup_path.write_text(json.dumps(dup_report, indent=2) + "\n", encoding="utf-8")

    logger.info("Saved splits to %s", splits_dir)
    logger.info("Saved summary to %s and duplicates report to %s", summary_path, dup_path)

    if not args.skip_plot:
        try:
            plot_path = save_class_distribution_plot(
                summary, reports_dir / "class_distribution.png"
            )
            logger.info("Saved class distribution plot to %s", plot_path)
        except ImportError as exc:
            logger.warning("Skipping class distribution plot: %s", exc)

    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
