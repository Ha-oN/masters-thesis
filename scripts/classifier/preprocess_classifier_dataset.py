from masters_thesis.classifier.nak_parser import build_nak_parquet
from masters_thesis.classifier.prepare_dataset import main
from masters_thesis.config import settings

if __name__ == "__main__":
    raw_parquet = settings.paths.classifier_dataset_parquet
    split_dir = settings.paths.processed / "splits_temporal"
    splits_exist = all((split_dir / f"{s}.parquet").exists() for s in ("train", "val", "test"))

    if not raw_parquet.exists() and not splits_exist:
        build_nak_parquet(settings.paths.classifier_dataset_zip, settings.paths.processed)
    main()