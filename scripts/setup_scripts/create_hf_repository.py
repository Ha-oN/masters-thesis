from masters_thesis.hf_storage import ensure_dataset_repo
from dotenv import load_dotenv, find_dotenv
import os
from masters_thesis.config import settings



default_repo_id = settings.hf_dataset_id
if not default_repo_id:
    raise ValueError("HF_DATASET_ID not found in .env file. Please set it to your Hugging Face dataset repository ID.")

ensure_dataset_repo(repo_id=default_repo_id, private=True)