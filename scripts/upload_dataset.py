import os 
from dotenv import load_dotenv
from huggingface_hub import HfApi, create_repo

load_dotenv()
repo_id = os.getenv("HF_DATASET_ID")
token = os.getenv("HF_TOKEN")

api = HfApi()

create_repo(repo_id=repo_id, token=token, repo_type="dataset", exist_ok=True, private=True) 

api.upload_file(
    path_or_fileobj="../data/raw/articles_sample.zip",
    path_in_repo="raw/articles_sample.zip",
    repo_id=repo_id,
    repo_type="dataset",
)

print(f"Uploaded raw zip to https://huggingface.co/datasets/{repo_id}")