from masters_thesis.hf_storage import upload_to_hub
from dotenv import load_dotenv, find_dotenv
import os
from masters_thesis.config import settings



if __name__ == "__main__":
    load_dotenv(find_dotenv())
    repo_id = settings.hf.dataset_id
    if not repo_id:
        raise ValueError("HF_DATASET_ID not found in .env file. Please set it to your Hugging Face dataset repository ID.")

    # Uploading the raw dataset for the classifier
    local_path = settings.hf.path_raw_dataset_path_classifier
    if not local_path:
        raise ValueError("RAW_DATASET_PATH_CLASSIFIER not found in .env file. Please set it to the path of your raw dataset.")

    upload_to_hub(
        local_path=local_path,
        repo_id=repo_id,
        path_in_repo=settings.hf_raw_dataset_path_classifier,
        private=True
    )

    # uploading other datasets to you hub.....
    



