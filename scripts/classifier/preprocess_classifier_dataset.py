from masters_thesis.classifier.prepare_dataset import main
from masters_thesis.classifier.nak_parser import build_nak_parquet
from masters_thesis.config import settings


if __name__ == "__main__":
    build_nak_parquet(settings.paths.classifier_dataset_zip, settings.paths.processed)
    main()
