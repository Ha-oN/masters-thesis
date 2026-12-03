from masters_thesis.hf_storage import upload_to_hub
from dotenv import load_dotenv, find_dotenv
import os




if __name__ == "__main__":
    load_dotenv(find_dotenv())
    repo_id = os.getenv("HF_DATASET_ID")
    if not repo_id:
        raise ValueError("HF_DATASET_ID not found in .env file. Please set it to your Hugging Face dataset repository ID.")

    # Uploading the raw dataset for the classifier
    local_path = os.getenv("RAW_DATASET_PATH_CLASSIFIER")
    if not local_path:
        raise ValueError("RAW_DATASET_PATH_CLASSIFIER not found in .env file. Please set it to the path of your raw dataset.")

    upload_to_hub(
        local_path=local_path,
        repo_id=repo_id,
        path_in_repo=os.getenv("HF_RAW_DATASET_PATH_CLASSIFIER"),
        private=True
    )

    # uploading other datasets to you hub.....
    



