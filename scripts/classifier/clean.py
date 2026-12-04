"""
Announce and remove raw/intermediate classifier dataset files to reclaim disk space
once the final anonymised temporal splits are verified.

Usage:
    uv run python scripts/classifier/clean.py --dry-run
    uv run python scripts/classifier/clean.py --keep-notebook   # Keeps classifier_dataset.parquet for EDA notebook
    uv run python scripts/classifier/clean.py --all             # Deletes everything except splits_temporal/
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pyarrow.parquet as pq

from masters_thesis.config import settings
from masters_thesis.fs_utils import delete_file, format_bytes


def verify_splits(split_dir: Path) -> None:
    """Ensure train, val, and test splits exist, are non-empty, and contain 'text_masked'."""
    for split_name in ("train", "val", "test"):
        split_path = split_dir / f"{split_name}.parquet"
        if not split_path.is_file() or split_path.stat().st_size == 0:
            raise RuntimeError(f"Aborting cleanup: missing or empty split {split_path}")
        schema = pq.read_schema(split_path)
        if "text_masked" not in schema.names or pq.read_metadata(split_path).num_rows == 0:
            raise RuntimeError(f"Aborting cleanup: {split_path} lacks rows or 'text_masked'")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Clean raw and intermediate classifier dataset files."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview files to be deleted and space to be freed without deleting anything.",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--keep-notebook",
        action="store_true",
        default=True,
        help="Keep classifier_dataset.parquet so the EDA notebook can still be re-run (default).",
    )
    mode.add_argument(
        "--all",
        action="store_true",
        help="Delete ALL raw/intermediate files including classifier_dataset.parquet.",
    )
    args = parser.parse_args()
    keep_notebook = not args.all

    split_dir = settings.paths.processed / "splits_temporal"
    raw_parquet = settings.paths.classifier_dataset_parquet

    print("Verifying final anonymized splits before cleanup...")
    verify_splits(split_dir)

    targets: list[Path] = [
        settings.paths.processed / f"{raw_parquet.stem}_clean.parquet",
        *sorted(settings.paths.raw.glob("*")),
        *sorted(split_dir.glob(".*_ckpt.parquet")),
    ]

    if keep_notebook:
        print(
            f"\n[NOTE] --keep-notebook active: preserving {raw_parquet.name} "
            "so notebooks/preprocessing.ipynb remains re-runnable."
        )
    else:
        print(
            f"\n[WARNING] --all active: deleting {raw_parquet.name} as well. "
            "Re-running notebooks/preprocessing.ipynb will require re-downloading/building it."
        )
        targets.insert(0, raw_parquet)

    print(f"\n{'[DRY RUN] ' if args.dry_run else ''}Cleaning intermediate classifier files:")
    total_freed = 0
    for target in targets:
        if target.is_file():
            total_freed += delete_file(target, dry_run=args.dry_run)

    summary_verb = "Would free" if args.dry_run else "Freed"
    print(f"\nDone. {summary_verb} {format_bytes(total_freed)} total.")


if __name__ == "__main__":
    main()