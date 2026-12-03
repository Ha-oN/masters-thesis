from masters_thesis.hf_storage import download_from_hub
from dotenv import load_dotenv, find_dotenv
import os
from masters_thesis.config import settings

if not settings.path_raw_datasets:
    raise ValueError("PATH_RAW_DATASETS not found in .env file. Please set it to the path where your raw datasets should be downloaded.")

download_from_hub(
    repo_id=settings.hf_dataset_id,
    path_in_repo=settings.hf_raw_dataset_path_classifier,
    local_dir=settings.path_raw_datasets
)
