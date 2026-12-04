"""
Master orchestrator for the classifier dataset pipeline:
  1. download_data  -> Fetch raw NAK archive from Hugging Face Hub
  2. preprocess     -> Parse XML, filter/dedup, split temporally, and NER-mask
  3. clean          -> Reclaim disk space once final splits are verified

Usage:
    # Run full pipeline (skips completed steps; removes raw zip/temp files while keeping classifier_dataset.parquet for the EDA notebook)
    uv run python scripts/classifier/classifier.py

    # Force a fresh redownload from Hugging Face and rebuild all splits & NER masks from scratch
    uv run python scripts/classifier/classifier.py --force

    # Run download and preprocessing without deleting any raw or intermediate files afterward
    uv run python scripts/classifier/classifier.py --no-clean

    # Run full pipeline and delete ALL raw/intermediate files afterward (including classifier_dataset.parquet, keeping only splits_temporal/)
    uv run python scripts/classifier/classifier.py --clean-all

    # Preview which files would be deleted during cleanup without actually removing anything
    uv run python scripts/classifier/classifier.py --dry-run

    # Run only a single pipeline stage (e.g., force-rebuild preprocessing without re-downloading or cleaning)
    uv run python scripts/classifier/classifier.py preprocess --force
"""

from __future__ import annotations

import argparse

from masters_thesis.runner import run_script

SCRIPTS = {
    "download_data": "scripts/classifier/download_classifier_dataset.py",
    "preprocess": "scripts/classifier/preprocess_classifier_dataset.py",
    "clean": "scripts/classifier/clean.py",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the NAK classifier dataset pipeline (download -> preprocess -> clean)."
    )
    parser.add_argument(
        "targets",
        nargs="*",
        default=["all"],
        help=f"Specific steps to run ({', '.join(SCRIPTS.keys())}), or 'all' (default).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Force re-downloading and re-running preprocessing from scratch.",
    )
    parser.add_argument(
        "--no-clean",
        action="store_true",
        help="Skip the post-pipeline cleanup step.",
    )
    parser.add_argument(
        "--clean-all",
        action="store_true",
        help="Delete ALL intermediate files during cleanup, including classifier_dataset.parquet.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview cleanup deletions without removing any files.",
    )
    args, unknown_args = parser.parse_known_args()

    to_run = list(SCRIPTS.keys()) if "all" in args.targets else args.targets
    for name in to_run:
        if name not in SCRIPTS:
            parser.error(f"Unknown target '{name}'. Valid choices: {', '.join(SCRIPTS.keys())}, all")

    if args.no_clean and "clean" in to_run:
        to_run = [step for step in to_run if step != "clean"]
        print("[INFO] --no-clean active: skipping cleanup step.")

    for step in to_run:
        step_args: list[str] = list(unknown_args)

        if step in ("download_data", "preprocess") and args.force:
            step_args.append("--force")

        if step == "clean":
            if args.clean_all:
                step_args.append("--all")
            if args.dry_run:
                step_args.append("--dry-run")

        run_script(step, SCRIPTS[step], step_args)


if __name__ == "__main__":
    main()