"""
Experiment 2 & 3: Contextual Pretrained Encoder Fine-Tuning
  - NB-BERT  (NbAiLab/nb-bert-base)
  - NorBERT3 (ltg/norbert3-base)
  - mBERT    (bert-base-multilingual-cased)

Supports 10-class outlet attribution, input representation ablations (Exp 3),
and one-vs-rest binary outlet detection (--target-outlet).
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pandas as pd
import torch
from datasets import Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from masters_thesis.classifier.eval_utils import (
    OUTLET_LABELS,
    encode_targets,
    evaluate_binary_predictions,
    evaluate_multiclass_predictions,
    extract_representation,
    get_results_dir,
    load_split,
    save_run_artifacts,
)

from masters_thesis.config import settings

MODEL_REGISTRY = settings.classifier.encoder_registry

DELEX_SPECIAL_TOKENS = list(settings.classifier.delex_special_tokens)


def _resolve_device_and_precision() -> tuple[str, bool, bool]:
    """Detect optimal accelerator and mixed-precision flags."""
    if torch.cuda.is_available():
        use_bf16 = torch.cuda.is_bf16_supported()
        return "cuda", not use_bf16, use_bf16
    if torch.backends.mps.is_available():
        return "mps", False, False
    return "cpu", False, False


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def train_and_evaluate_transformer(
    model_key: str,
    text_col: str = "text_masked",
    representation: str = "full_512",
    target_outlet: str | None = None,
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 2,
    learning_rate: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.06,
    max_length: int = 512,
    seed: int = 42,
    experiment_name: str = "exp2_pretrained_encoders",
) -> dict[str, Any]:
    """Fine-tune a pretrained encoder and evaluate on temporal val (2018) and test (2019)."""
    if model_key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_key '{model_key}'. Valid: {list(MODEL_REGISTRY.keys())}")

    set_seed(seed)
    spec = MODEL_REGISTRY[model_key]
    hf_id = spec["hf_id"]
    trust_remote_code = spec["trust_remote_code"]

    task_tag = f"binary_{target_outlet}" if target_outlet else "multiclass_10outlets"
    exp_dir = get_results_dir(f"{experiment_name}/{task_tag}")
    run_dir = exp_dir / f"{model_key}_{text_col}_{representation}"
    ckpt_dir = run_dir / "checkpoints"

    device_name, use_fp16, use_bf16 = _resolve_device_and_precision()
    print(
        f"\n{'=' * 60}\n"
        f"Training {model_key} ({hf_id}) | task={task_tag} | repr={representation} | device={device_name}\n"
        f"{'=' * 60}"
    )

    cols = ["source", "archive_year", text_col]
    df_train = load_split("train", columns=cols)
    df_val = load_split("val", columns=cols)
    df_test = load_split("test", columns=cols)

    # Extract input text representation (skip redundant NB-BERT re-tokenization for full_512)
    if representation == "full_512":
        X_train_txt = df_train[text_col].fillna("").tolist()
        X_val_txt = df_val[text_col].fillna("").tolist()
        X_test_txt = df_test[text_col].fillna("").tolist()
    else:
        X_train_txt = extract_representation(df_train, representation=representation, text_col=text_col)
        X_val_txt = extract_representation(df_val, representation=representation, text_col=text_col)
        X_test_txt = extract_representation(df_test, representation=representation, text_col=text_col)

    if target_outlet is None:
        label2id = {lbl: idx for idx, lbl in enumerate(OUTLET_LABELS)}
        id2label = {idx: lbl for idx, lbl in enumerate(OUTLET_LABELS)}
        y_train = df_train["source"].map(label2id).to_numpy()
        y_val = df_val["source"].map(label2id).to_numpy()
        y_test = df_test["source"].map(label2id).to_numpy()
        num_labels = len(OUTLET_LABELS)
    else:
        label2id = {"OTHER": 0, target_outlet: 1}
        id2label = {0: "OTHER", 1: target_outlet}
        y_train = encode_targets(df_train["source"], target_outlet=target_outlet)
        y_val = encode_targets(df_val["source"], target_outlet=target_outlet)
        y_test = encode_targets(df_test["source"], target_outlet=target_outlet)
        num_labels = 2

    tokenizer = AutoTokenizer.from_pretrained(hf_id, trust_remote_code=trust_remote_code)
    num_added = tokenizer.add_special_tokens({"additional_special_tokens": DELEX_SPECIAL_TOKENS})

    def _tokenize(batch: dict[str, list[Any]]) -> dict[str, Any]:
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    print("Tokenizing train / val / test splits...")
    train_ds = Dataset.from_dict({"text": X_train_txt, "label": y_train.tolist()}).map(
        _tokenize, batched=True, batch_size=2048, remove_columns=["text"]
    )
    val_ds = Dataset.from_dict({"text": X_val_txt, "label": y_val.tolist()}).map(
        _tokenize, batched=True, batch_size=2048, remove_columns=["text"]
    )
    test_ds = Dataset.from_dict({"text": X_test_txt, "label": y_test.tolist()}).map(
        _tokenize, batched=True, batch_size=2048, remove_columns=["text"]
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        hf_id,
        num_labels=num_labels,
        label2id=label2id,
        id2label=id2label,
        trust_remote_code=trust_remote_code,
    )
    if num_added > 0:
        model.resize_token_embeddings(len(tokenizer))

    # Optional class-weighted loss for imbalanced 1:9 binary one-vs-rest detection
    class TrainerWithOptionalWeights(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            if target_outlet is not None:
                pos_count = max(int((y_train == 1).sum()), 1)
                neg_count = max(int((y_train == 0).sum()), 1)
                weights = torch.tensor(
                    [1.0, neg_count / pos_count], device=logits.device, dtype=logits.dtype
                )
                loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
            else:
                loss_fn = torch.nn.CrossEntropyLoss()
            loss = loss_fn(logits.view(-1, num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    def _compute_trainer_metrics(eval_pred) -> dict[str, float]:
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        if target_outlet is None:
            y_true_str = [id2label[int(i)] for i in labels]
            y_pred_str = [id2label[int(i)] for i in preds]
            res = evaluate_multiclass_predictions(y_true_str, y_pred_str, labels=OUTLET_LABELS)
            return {"macro_f1": res["macro_f1"], "accuracy": res["accuracy"]}
        probs = _softmax(logits)[:, 1]
        res = evaluate_binary_predictions(labels, preds, y_score=probs, target_outlet=target_outlet)
        return {"positive_f1": res["positive_f1"], "macro_f1": res["macro_f1"], "accuracy": res["accuracy"]}

    metric_for_best = "macro_f1" if target_outlet is None else "positive_f1"
    steps_per_epoch = math.ceil(len(train_ds) / (batch_size * grad_accum))
    eval_steps = max(steps_per_epoch // 2, 100)

    training_args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size * 2,
        gradient_accumulation_steps=grad_accum,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        warmup_ratio=warmup_ratio,
        lr_scheduler_type="cosine",
        eval_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model=metric_for_best,
        greater_is_better=True,
        logging_steps=200,
        fp16=use_fp16,
        bf16=use_bf16,
        dataloader_num_workers=0,
        report_to="none",
        seed=seed,
    )

    trainer = TrainerWithOptionalWeights(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=_compute_trainer_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    t0 = time.perf_counter()
    trainer.train()
    train_seconds = round(time.perf_counter() - t0, 2)

    # Save best model & tokenizer for downstream analysis / inference
    best_model_dir = run_dir / "best_model"
    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))

    # Final evaluation on val and test
    val_out = trainer.predict(val_ds)
    test_out = trainer.predict(test_ds)

    val_probs = _softmax(val_out.predictions)
    test_probs = _softmax(test_out.predictions)
    val_pred_ids = np.argmax(val_probs, axis=-1)
    test_pred_ids = np.argmax(test_probs, axis=-1)

    if target_outlet is None:
        val_pred_labels = [id2label[int(i)] for i in val_pred_ids]
        test_pred_labels = [id2label[int(i)] for i in test_pred_ids]
        val_metrics = evaluate_multiclass_predictions(
            df_val["source"].to_numpy(), val_pred_labels, labels=OUTLET_LABELS
        )
        test_metrics = evaluate_multiclass_predictions(
            df_test["source"].to_numpy(), test_pred_labels, labels=OUTLET_LABELS
        )

        val_preds_df = pd.DataFrame({
            "source": df_val["source"],
            "y_true": df_val["source"],
            "y_pred": val_pred_labels,
        })
        test_preds_df = pd.DataFrame({
            "source": df_test["source"],
            "y_true": df_test["source"],
            "y_pred": test_pred_labels,
        })
        for i, lbl in enumerate(OUTLET_LABELS):
            val_preds_df[f"prob_{lbl}"] = val_probs[:, i].astype(np.float32)
            test_preds_df[f"prob_{lbl}"] = test_probs[:, i].astype(np.float32)
    else:
        val_metrics = evaluate_binary_predictions(
            y_val, val_pred_ids, y_score=val_probs[:, 1], target_outlet=target_outlet
        )
        test_metrics = evaluate_binary_predictions(
            y_test, test_pred_ids, y_score=test_probs[:, 1], target_outlet=target_outlet
        )
        val_preds_df = pd.DataFrame({
            "source": df_val["source"],
            "y_true": y_val,
            "y_pred": val_pred_ids,
            "score_pos": val_probs[:, 1].astype(np.float32),
        })
        test_preds_df = pd.DataFrame({
            "source": df_test["source"],
            "y_true": y_test,
            "y_pred": test_pred_ids,
            "score_pos": test_probs[:, 1].astype(np.float32),
        })

    print(
        f"\n[{model_key}] Results ({task_tag} | {representation}):\n"
        f"  VAL  {metric_for_best}: {val_metrics[metric_for_best]:.4f} | Acc: {val_metrics['accuracy']:.4f}\n"
        f"  TEST {metric_for_best}: {test_metrics[metric_for_best]:.4f} | Acc: {test_metrics['accuracy']:.4f} "
        f"(trained in {train_seconds}s)"
    )

    save_run_artifacts(
        run_dir=run_dir,
        config={
            "experiment": experiment_name,
            "task": task_tag,
            "target_outlet": target_outlet,
            "model_key": model_key,
            "hf_id": hf_id,
            "text_col": text_col,
            "representation": representation,
            "epochs": epochs,
            "batch_size": batch_size,
            "grad_accum": grad_accum,
            "learning_rate": learning_rate,
            "max_length": max_length,
            "seed": seed,
            "train_seconds": train_seconds,
        },
        val_metrics=val_metrics,
        test_metrics=test_metrics,
        val_preds_df=val_preds_df,
        test_preds_df=test_preds_df,
    )

    return {
        "task": task_tag,
        "model": model_key,
        "hf_id": hf_id,
        "text_col": text_col,
        "representation": representation,
        f"val_{metric_for_best}": val_metrics[metric_for_best],
        "val_accuracy": val_metrics["accuracy"],
        f"test_{metric_for_best}": test_metrics[metric_for_best],
        "test_accuracy": test_metrics["accuracy"],
        "train_seconds": train_seconds,
    }


def run_transformer_suite(
    models: list[str] | None = None,
    text_col: str = "text_masked",
    representation: str = "full_512",
    target_outlet: str | None = None,
    epochs: int = 3,
    batch_size: int = 16,
    grad_accum: int = 2,
    learning_rate: float = 2e-5,
    experiment_name: str = "exp2_pretrained_encoders",
) -> pd.DataFrame:
    """Train and evaluate a sequence of pretrained encoders and save a comparison summary CSV."""
    selected = models or list(MODEL_REGISTRY.keys())
    task_tag = f"binary_{target_outlet}" if target_outlet else "multiclass_10outlets"
    exp_dir = get_results_dir(f"{experiment_name}/{task_tag}")

    summary_rows: list[dict[str, Any]] = []
    for model_key in selected:
        row = train_and_evaluate_transformer(
            model_key=model_key,
            text_col=text_col,
            representation=representation,
            target_outlet=target_outlet,
            epochs=epochs,
            batch_size=batch_size,
            grad_accum=grad_accum,
            learning_rate=learning_rate,
            experiment_name=experiment_name,
        )
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = exp_dir / f"summary_{text_col}_{representation}.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved summary -> {summary_path}")
    print(summary_df.to_string(index=False))
    return summary_df