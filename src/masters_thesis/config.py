import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(PROJECT_ROOT / ".env")


def resolve_project_path(env_var: str, default: str) -> Path:
    """
    Resolve a filesystem path from an environment variable.

    Relative paths are interpreted relative to PROJECT_ROOT, while absolute
    paths are used directly. If the environment variable is not defined,
    the provided default path is used.

    Args:
        env_var (str): Name of the environment variable containing the path.
        default (str): Default path to use if the environment variable is not set.

    Returns:
        Path: An expanded, normalized absolute filesystem path.
    """
    path = Path(os.getenv(env_var, default)).expanduser()

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    return path.resolve()


@dataclass(frozen=True)
class PathsConfig:
    root: Path = PROJECT_ROOT
    data: Path = PROJECT_ROOT / "data"
    raw: Path = PROJECT_ROOT / "data" / "raw"
    processed: Path = PROJECT_ROOT / "data" / "processed"
    sample: Path = PROJECT_ROOT / "data" / "sample"
    cache: Path = PROJECT_ROOT / "data" / "cache"
    results: Path = PROJECT_ROOT / "results"
    configs: Path = PROJECT_ROOT / "configs"

    # Classifier paths
    classifier_dataset_zip: Path = field(
        default_factory=lambda: resolve_project_path(
            "PATH_RAW_CLASSIFIER_DATASET",
            "data/raw/classifier_dataset.zip",
        )
    )
    classifier_dataset_parquet: Path = processed / "classifier_dataset.parquet"
    splits_temporal: Path = processed / "splits_temporal"
    classifier_results: Path = results / "classifier"


@dataclass(frozen=True)
class ClassifierConfig:
    outlet_labels: tuple[str, ...] = (
        "AA", "AP", "BT", "DA", "DB", "DN", "FV", "NL", "SA", "VG"
    )
    delex_special_tokens: tuple[str, ...] = (
        "[PER]", "[LOC]", "[ORG]", "[DATE]", "[OUTLET]"
    )
    ner_model_id: str = "NbAiLab/nb-bert-base-ner"
    default_tokenizer_id: str = "NbAiLab/nb-bert-base"
    max_length: int = 512
    seed: int = 42

    # Experiment 2 encoder registry
    encoder_registry: dict[str, dict[str, Any]] = field(
        default_factory=lambda: {
            "nb-bert": {
                "hf_id": "NbAiLab/nb-bert-base",
                "trust_remote_code": False,
            },
            "norbert3": {
                "hf_id": "ltg/norbert3-base",
                "trust_remote_code": True,
            },
            "mbert": {
                "hf_id": "bert-base-multilingual-cased",
                "trust_remote_code": False,
            },
        }
    )

    # Default fine-tuning hyperparameters
    epochs: int = 3
    batch_size: int = 16
    grad_accum: int = 2
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.06


@dataclass(frozen=True)
class HFConfig:
    token: str | None = os.getenv("HF_TOKEN")
    dataset_id: str = os.getenv("HF_DATASET_ID", "")

    # Paths in the repository
    path_raw_dataset_path_classifier: str = os.getenv(
        "HF_RAW_DATASET_PATH_CLASSIFIER",
        "raw_datasets/classifier_dataset.jsonl",
    )


@dataclass(frozen=True)
class LLMConfig:
    openai_api_key: str | None = os.getenv("OPENAI_API_KEY")
    anthropic_api_key: str | None = os.getenv("ANTHROPIC_API_KEY")


@dataclass(frozen=True)
class Settings:
    paths: PathsConfig = field(default_factory=PathsConfig)
    classifier: ClassifierConfig = field(default_factory=ClassifierConfig)
    hf: HFConfig = field(default_factory=HFConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)

    def ensure_dirs(self) -> None:
        for folder in (
            self.paths.raw,
            self.paths.processed,
            self.paths.cache,
            self.paths.results,
            self.paths.classifier_results,
        ):
            folder.mkdir(parents=True, exist_ok=True)


settings = Settings()