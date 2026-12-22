"""CLI entry point for Phase 1 FracAtlas dataset inspection."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from fracturelens.utils.config import load_config, resolve_path
from fracturelens.utils.dataset_inspector import inspect_fracatlas
from fracturelens.utils.reproducibility import configure_logging


def build_parser() -> argparse.ArgumentParser:
    """Create argument parser for the dataset inspection CLI."""
    parser = argparse.ArgumentParser(
        description="Inspect a local FracAtlas dataset directory without modifying it."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config file.",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=None,
        help="Override paths.data_root from the config file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON inspection report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run dataset inspection and print a JSON summary."""
    args = build_parser().parse_args(argv)
    config = load_config(args.config)
    logger = configure_logging(
        level=config["logging"]["level"],
        json_format=config["logging"]["json_format"],
    )

    data_root = (
        args.data_root
        if args.data_root is not None
        else resolve_path(config["paths"]["data_root"])
    )
    dataset_cfg = config["dataset"]
    report = inspect_fracatlas(
        data_root=data_root,
        metadata_csv=dataset_cfg["metadata_csv"],
        image_id_column=dataset_cfg["image_id_column"],
        label_column=dataset_cfg["label_column"],
    )

    serialized = json.dumps(report, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        logger.info("Saved inspection report to %s", args.output)

    print(serialized)
    if not report["exists"]:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
