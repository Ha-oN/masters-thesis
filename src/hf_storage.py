import os 
from pathlib import Path 
from dotenv import load_dotenv, find_dotenv
from huggingface_hub import HfApi, create_repo, hf_hub_download
import socket

load_dotenv(find_dotenv())

_orig_getaddrinfo = socket.getaddrinfo


def _hf_ipv4_getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if isinstance(host, str) and (host.endswith("huggingface.co") or host.endswith("hf.co")):
        family = socket.AF_INET
    return _orig_getaddrinfo(host, port, family, type, proto, flags)


socket.getaddrinfo = _hf_ipv4_getaddrinfo

def get_hf_client() -> tuple[HfApi, str]:
    """
    Loads credentials from .env and return an authenticated HfApi client.
    """
    token = os.getenv("HF_TOKEN")
    if not token:
        raise ValueError("HF_TOKEN not found in .env file. Please set it to your Hugging Face token.")
    return HfApi(token=token), token

def ensure_dataset_repo(repo_id: str, private: bool = True) -> str:
    """
    Create the Hugging Face repository if it does not already exist. and return the link to the repository
    """
    _, token = get_hf_client()
    create_repo(repo_id=repo_id, token=token, repo_type="dataset", exist_ok=True, private=private)
    return f"https://huggingface.co/datasets/{repo_id}"

def upload_to_hub(
        local_path: str | Path, 
        repo_id: str,
        path_in_repo: str | Path | None = None,
        private: bool = True
) -> str:
    """
    Uploads a file to the Hugging Face repository for the project
        Args:
        local_path (str | Path): The local path to the file to upload.
        repo_id (str): The repository ID on Hugging Face.
        path_in_repo (str | Path | None): The path in the repository where the file will be uploaded. 
                                           If None, the file will be uploaded to the root of the repository.
        private (bool): Whether the repository is private or public.
        Returns:
        str: The URL of the uploaded file.
    """
    local_file = Path(local_path)
    if not local_file.exists():
        raise FileNotFoundError(f"File {local_file} does not exist.")

    api, _ = get_hf_client()
    ensure_dataset_repo(repo_id, private=private)

    target_path = path_in_repo or f"{local_file.name}"
    api.upload_file(
        path_or_fileobj=str(local_file),
        path_in_repo=str(target_path),
        repo_id=repo_id,
        repo_type="dataset",
    )
    url = f"https://huggingface.co/datasets/{repo_id}/blob/main/{target_path}"
    print(f"Uploaded {local_file.name} to {url}")
    return url

def download_from_hub(
        repo_id: str,
        path_in_repo: str,
        local_dir: str | Path = "./data/",
) -> Path:
    """
    Downloads a specific file from the Hugging Face repository for the project.
        Args:
        repo_id (str): The repository ID on Hugging Face.
        path_in_repo (str): The path to the file in the repository.
        local_dir (str | Path): The local directory where the file will be saved.
        Returns:
        Path: The local path to the downloaded file.
    """
    _, token = get_hf_client()
    dowloaded_path = hf_hub_download(
        repo_id=repo_id,
        filename=path_in_repo,
        repo_type="dataset",
        local_dir=str(local_dir),
        token=token,
    )
    return Path(dowloaded_path)