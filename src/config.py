import os
from pathlib import Path
from dotenv import load_dotenv, find_dotenv

load_dotenv(find_dotenv())

# Hugging Face settings
HF_DATASET_ID = os.getenv("HF_DATASET_ID", "Nooaaahhhh/master-thesis-repo")
HF_RAW_DATASET_PATH_CLASSIFIER = "raw/classifier_dataset.zip"

# Local directories (allows optional override from .env if needed on a server)
DATA_DIR = Path(os.getenv("DATA_DIR", "./data"))
PATH_RAW_DATASETS = DATA_DIR / "raw"
DATA_CACHE_DIR = DATA_DIR / "cache"

# Specific dataset file paths
RAW_DATASET_PATH_CLASSIFIER = PATH_RAW_DATASETS / "classifier_dataset.zip"