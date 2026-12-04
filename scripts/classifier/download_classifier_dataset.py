import argparse
from masters_thesis.config import settings
from masters_thesis.hf_storage import download_from_hub


def main() -> None:
    parser = argparse.ArgumentParser(description="Download NAK classifier dataset from Hugging Face.")
    parser.add_argument("--force", action="store_true", help="Force re-download even if files exist locally.")
    args = parser.parse_args()

    if not settings.paths.raw:
        raise ValueError(
            "PATH_RAW_DATASETS not found in .env file. Please set it to the path where your raw datasets should be downloaded."
        )

    zip_path = settings.paths.classifier_dataset_zip
    raw_parquet = settings.paths.classifier_dataset_parquet
    split_dir = settings.paths.processed / "splits_temporal"
    splits_exist = all((split_dir / f"{s}.parquet").exists() for s in ("train", "val", "test"))

    if not args.force and (zip_path.exists() or raw_parquet.exists() or splits_exist):
        print("Skipping download: dataset (or processed splits) already present locally.")
        return

    download_from_hub(
        repo_id=settings.hf.dataset_id,
        path_in_repo=settings.hf.path_raw_dataset_path_classifier,
        local_dir=settings.paths.raw,
        force=args.force,
    )


if __name__ == "__main__":
    main()