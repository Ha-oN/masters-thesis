import os 
from pathlib import Path 
from dotenv import load_dotenv, find_dotenv
from huggingface_hub import HfApi, create_repo, hf_hub_download
import socket
import shutil
from masters_thesis.config import settings
import stat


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
    if not settings.hf.token:
        raise ValueError("HF_TOKEN not found in .env file. Please set it to your Hugging Face token.")
    return HfApi(token=settings.hf.token), settings.hf.token


def ensure_dataset_repo(repo_id: str | None = None, private: bool = True) -> str:
    """Creates the Hugging Face dataset repository if it does not exist and returns its URL."""
    target_repo = repo_id or settings.hf.dataset_id
    if not target_repo:
        raise ValueError("HF_DATASET_ID not set in .env and no repo_id provided.")

    _, token = get_hf_client()
    create_repo(repo_id=target_repo, token=token, repo_type="dataset", exist_ok=True, private=private)
    return f"https://huggingface.co/datasets/{target_repo}"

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
    target_repo = repo_id or settings.hf.dataset_id
    local_file = Path(local_path)
    if not local_file.exists():
        raise FileNotFoundError(f"File {local_file} does not exist.")

    api, _ = get_hf_client()
    ensure_dataset_repo(repo_id, private=private)

    target_path = path_in_repo or f"{local_file.name}"
    api.upload_file(
        path_or_fileobj=str(local_file),
        path_in_repo=str(target_path),
        repo_id=target_repo,
        repo_type="dataset",
    )
    url = f"https://huggingface.co/datasets/{target_repo}/blob/main/{target_path}"
    print(f"Uploaded {local_file.name} to {url}")
    return url

def download_from_hub(
    repo_id: str,
    path_in_repo: str,
    local_dir: str | Path = "./data/",
    force: bool = False,
) -> Path:
    """
    Downloads a specific file from Hugging Face directly into `local_dir`
    (or saves it to `local_dir` if a full file path is given), without
    recreating Hugging Face subfolder trees.
    """
    target_repo = repo_id or settings.hf.dataset_id
    target = Path(local_dir)
    repo_filename = Path(path_in_repo).name

    dest_path = target if target.suffix else target / repo_filename
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    if dest_path.exists() and not force:
        print(f"Skipping download (already exists): {dest_path}")
        return dest_path

    _, token = get_hf_client()
    cached_path = hf_hub_download(
        repo_id=target_repo,
        filename=path_in_repo,
        repo_type="dataset",
        token=token,
    )

    if dest_path.exists():
        os.chmod(dest_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)

    shutil.copy2(cached_path, dest_path)
    os.chmod(dest_path, stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP | stat.S_IROTH)
    return dest_path