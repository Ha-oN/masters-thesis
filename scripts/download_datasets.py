from src.hf_storage import download_from_hub
from dotenv import load_dotenv, find_dotenv
import os

load_dotenv(find_dotenv())

PATH_CLASSIFIER_RAW_DATASET = os.getenv("PATH_CLASSIFIER_RAW_DATASET")
if not PATH_CLASSIFIER_RAW_DATASET:
    raise ValueError("PATH_CLASSIFIER_RAW_DATASET not found in .env file. Please set it to the path of your raw dataset.")

download_from_hub(
    repo_id=os.getenv("HF_DATASET_ID"),
    path_in_repo="raw/classifier_dataset.zip",
    local_dir=PATH_CLASSIFIER_RAW_DATASET
)
