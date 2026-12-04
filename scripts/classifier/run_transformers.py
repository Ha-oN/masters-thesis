"""
Run Experiment 2 (NB-BERT, NorBERT3, mBERT) & Experiment 3 (Input Representation Ablations)
for 10-class outlet attribution or one-vs-rest binary outlet detection.

Usage:
    # Run all three Experiment 2 encoders (nb-bert, norbert3, mbert) on anonymized 512-token input
    uv run python scripts/classifier/run_transformers.py

    # Run a single encoder first (e.g., NB-BERT)
    uv run python scripts/classifier/run_transformers.py --models nb-bert

    # Adjust batch size / gradient accumulation for local MPS or smaller GPU VRAM
    uv run python scripts/classifier/run_transformers.py --models nb-bert --batch-size 8 --grad-accum 4

    # Experiment 3: Run input representation ablation on best encoder
    uv run python scripts/classifier/run_transformers.py --models nb-bert --representation headline_only --experiment-name exp3_input_ablation
    uv run python scripts/classifier/run_transformers.py --models nb-bert --representation first_100_words --experiment-name exp3_input_ablation
    uv run python scripts/classifier/run_transformers.py --models nb-bert --representation first_200_words --experiment-name exp3_input_ablation
"""

from __future__ import annotations

import argparse

from masters_thesis.classifier.eval_utils import OUTLET_LABELS
from masters_thesis.classifier.transformers_trainer import (
    MODEL_REGISTRY,
    run_transformer_suite,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune Norwegian and multilingual BERT encoders for outlet classification."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(MODEL_REGISTRY.keys()),
        choices=list(MODEL_REGISTRY.keys()),
        help="One or more encoder keys to train (default: nb-bert norbert3 mbert).",
    )
    parser.add_argument(
        "--text-col",
        default="text_masked",
        choices=["text_masked", "text"],
        help="Input column to classify (default: text_masked).",
    )
    parser.add_argument(
        "--representation",
        default="full_512",
        choices=["headline_only", "first_100_words", "first_200_words", "full_512"],
        help="Input text representation within the 512-token window (default: full_512).",
    )
    parser.add_argument(
        "--target-outlet",
        default=None,
        choices=OUTLET_LABELS,
        help="Optional single outlet code (e.g. 'VG') for one-vs-rest binary classification.",
    )
    parser.add_argument("--epochs", type=int, default=3, help="Number of fine-tuning epochs (default: 3).")
    parser.add_argument("--batch-size", type=int, default=16, help="Per-device train batch size (default: 16).")
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps (default: 2).")
    parser.add_argument("--lr", type=float, default=2e-5, help="Peak learning rate (default: 2e-5).")
    parser.add_argument(
        "--experiment-name",
        default="exp2_pretrained_encoders",
        help="Output folder name under results/classifier/ (default: exp2_pretrained_encoders).",
    )
    args = parser.parse_args()

    run_transformer_suite(
        models=args.models,
        text_col=args.text_col,
        representation=args.representation,
        target_outlet=args.target_outlet,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        learning_rate=args.lr,
        experiment_name=args.experiment_name,
    )


if __name__ == "__main__":
    main()