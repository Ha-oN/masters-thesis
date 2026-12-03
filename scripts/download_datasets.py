from masters_thesis.hf_storage import download_from_hub
from dotenv import load_dotenv, find_dotenv
import os

load_dotenv(find_dotenv())

PATH__RAW_DATASETS = os.getenv("PATH_RAW_DATASETS")

if not PATH__RAW_DATASETS:
    raise ValueError("PATH_RAW_DATASETS not found in .env file. Please set it to the path where your raw datasets should be downloaded.")

download_from_hub(
    repo_id=os.getenv("HF_DATASET_ID"),
    path_in_repo=os.getenv("HF_RAW_DATASET_PATH_CLASSIFIER"),
    local_dir=PATH__RAW_DATASETS
)
