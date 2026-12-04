"""
Shared evaluation, text-represenation extraction, and result-persistence utilities
for multi-class outlet classification and one-vs-rest binary outlet detection.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from transformers import AutoTokenizer

from masters_thesis.config import settings

OUTLET_LABELS = list(settings.classifier.outlet_labels)

def get_results_dir(experiment_name: str) -> Path:
    """
    Return (and create if necessary) the output directory for a given experiment
    args:
        experiment_name (str) : name of the experiment
    output:
        path to that experiment
    """
    out_dir = settings.paths.classifier_results / experiment_name
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir

def load_split(
        split_name: str,
        columns: list[str] | None = None, 
        split_dir : Path | None = None,
) -> pd.DataFrame:
    """Load train, val, or test split from splits_temporal."""
    base = split_dir or settings.paths.splits_temporal
    path = base / f"{split_name}.parquet"
    return pd.read_parquet(path, columns=columns)

def encode_targets(
    sources: pd.Series | np.ndarray,
    target_outlet: str | None = None,
) -> np.ndarray:
    """
    Return multi-class outlet labels (when target_outlet is None) or
    binary one-vs-rest labels {0, 1} (when target_outlet is specified).
    """
    arr = np.asarray(sources)
    if target_outlet is None:
        return arr
    if target_outlet not in OUTLET_LABELS:
        raise ValueError(f"Unknown outlet '{target_outlet}'. Valid: {OUTLET_LABELS}")
    return (arr == target_outlet).astype(int)

def extract_representation(
    df: pd.DataFrame,
    representation: str = "full_512",
    text_col: str = "text_masked",
    tokenizer_name: str = settings.classifier.default_tokenizer_id,
) -> list[str]:
    """
    Extract one of the standardized, de-lexicalized input representations within the 512-token window:
      - 'headline_only'  : First paragraph/line (de-lexicalized headline)
      - 'first_100_words': Opening 100 whitespace-delimited words (headline + lead proxy)
      - 'first_200_words': Opening 200 whitespace-delimited words
      - 'full_512'       : Full 512-subword encoder window (default for Exp 1 & 2)
    """
    series = df[text_col].fillna("")

    if representation == "headline_only":
        return [t.split("\n\n", 1)[0].strip() for t in series]

    if representation == "first_100_words":
        return [" ".join(t.split()[:100]) for t in series]

    if representation == "first_200_words":
        return [" ".join(t.split()[:200]) for t in series]

    if representation == "full_512":
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        enc = tokenizer(
            series.tolist(),
            truncation=True,
            max_length=settings.classifier.max_length,
            add_special_tokens=False,
        )
        return tokenizer.batch_decode(enc["input_ids"], skip_special_tokens=True)

    raise ValueError(f"Unknown representation: {representation}")

def evaluate_multiclass_predictions(
    y_true: list[str] | np.ndarray,
    y_pred: list[str] | np.ndarray,
    labels: list[str] = OUTLET_LABELS,
) -> dict[str, Any]:
    """Compute Macro-F1, Weighted-F1, Accuracy, per-class metrics, and confusion matrix."""
    macro_f1 = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0))
    acc = float(accuracy_score(y_true, y_pred))
    report = classification_report(
        y_true, y_pred, labels=labels, output_dict=True, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()

    return {
        "task": "multiclass",
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
        "accuracy": round(acc, 6),
        "labels": labels,
        "per_class": {
            lbl: {
                "precision": round(float(report[lbl]["precision"]), 6),
                "recall": round(float(report[lbl]["recall"]), 6),
                "f1": round(float(report[lbl]["f1-score"]), 6),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels
        },
        "confusion_matrix": cm,
    }


def evaluate_binary_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_score: np.ndarray | None = None,
    target_outlet: str = "",
) -> dict[str, Any]:
    """Compute binary F1, Precision, Recall, Accuracy, ROC-AUC, and PR-AUC for one-vs-rest detection."""
    metrics: dict[str, Any] = {
        "task": "binary_ovr",
        "target_outlet": target_outlet,
        "positive_f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 6),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 6),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 6),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
    }
    if y_score is not None:
        metrics["roc_auc"] = round(float(roc_auc_score(y_true, y_score)), 6)
        metrics["pr_auc"] = round(float(average_precision_score(y_true, y_score)), 6)
    return metrics

def save_run_artifacts(
    run_dir: Path,
    config: dict[str, Any],
    val_metrics: dict[str, Any],
    test_metrics: dict[str, Any],
    val_preds_df: pd.DataFrame,
    test_preds_df: pd.DataFrame,
    extra_artifacts: dict[str, Any] | None = None,
) -> None:
    """Save metrics, config, and row-level predictions for downstream notebook analysis."""
    run_dir.mkdir(parents=True, exist_ok=True)

    payload: dict[str, Any] = {
        "config": config,
        "val": val_metrics,
        "test": test_metrics,
    }
    if extra_artifacts:
        payload["artifacts"] = extra_artifacts

    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    val_preds_df.to_parquet(run_dir / "val_predictions.parquet", index=False)
    test_preds_df.to_parquet(run_dir / "test_predictions.parquet", index=False)