from masters_thesis.hf_storage import download_from_hub
import os
from masters_thesis.config import settings


if __name__ == "__main__":
    if not settings.paths.raw:
        raise ValueError("PATH_RAW_DATASETS not found in .env file. Please set it to the path where your raw datasets should be downloaded.")


    # Download the classifier dataset from Hugging Face Hub to the local raw datasets directory
    download_from_hub(
        repo_id=settings.hf.dataset_id,
        path_in_repo=settings.hf.path_raw_dataset_path_classifier,
        local_dir=settings.paths.raw,
    )
