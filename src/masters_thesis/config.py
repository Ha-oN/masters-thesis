import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv

# Resolve repo root reliably: config.py -> masters_thesis -> src -> masters-thesis/
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Load .env from the project root regardless of where a script or notebook is launched
load_dotenv(PROJECT_ROOT / ".env")


def _resolve_path(env_var: str, default: str) -> Path:
    """Resolves relative paths against PROJECT_ROOT so notebooks and scripts agree."""
    raw = os.getenv(env_var, default).strip().strip('"').strip("'")
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p).resolve()


@dataclass(frozen=True)
class Settings:
    # Core directories
    project_root: Path = PROJECT_ROOT
    data_dir: Path = PROJECT_ROOT / "data"
    raw_datasets_dir: Path = _resolve_path("PATH_RAW_DATASETS", "data/raw")
    sample_data_dir: Path = PROJECT_ROOT / "data" / "sample"
    cache_dir: Path = _resolve_path("DATA_CACHE_DIR", "data/cache")

    # Hugging Face Hub settings
    hf_dataset_id: str = os.getenv("HF_DATASET_ID", "")
    hf_token: str | None = os.getenv("HF_TOKEN")
    hf_raw_dataset_path_classifier: str = os.getenv(
        "HF_RAW_DATASET_PATH_CLASSIFIER", "raw/classifier_dataset.zip"
    )

    # Local dataset file paths
    raw_dataset_path_classifier: Path = _resolve_path(
        "RAW_DATASET_PATH_CLASSIFIER", "data/raw/classifier_dataset.zip"
    )

    # Experiment tracking
    wandb_api_key: str | None = os.getenv("WANDB_API_KEY")

    def validate(self) -> None:
        """Fail fast with a clear message if critical env vars are missing."""
        if not self.hf_dataset_id:
            raise ValueError("HF_DATASET_ID is missing in .env")

    def ensure_dirs(self) -> None:
        """Creates local data and cache directories if they do not exist."""
        self.raw_datasets_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


# Singleton instance imported across the entire repo
settings = Settings()