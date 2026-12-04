"""
Run Experiment 1: Traditional ML Baselines (TF-IDF + Naive Bayes, Logistic Regression, Linear SVM)
for multi-class outlet attribution or one-vs-rest binary outlet detection.

Usage:
    # 10-class multi-outlet attribution on anonymized 512-token input (default)
    uv run python scripts/classifier/run_baselines.py

    # 10-class comparison on unmasked 'text'
    uv run python scripts/classifier/run_baselines.py --text-col text

    # Later: one-vs-rest binary detector for a specific outlet (e.g., VG)
    uv run python scripts/classifier/run_baselines.py --target-outlet VG
"""

from __future__ import annotations

import argparse

from masters_thesis.classifier.baselines import run_tfidf_baselines
from masters_thesis.classifier.eval_utils import OUTLET_LABELS


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run Experiment 1 TF-IDF baselines (multi-class or one-vs-rest binary)."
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
    parser.add_argument(
        "--max-features",
        type=int,
        default=100_000,
        help="Maximum TF-IDF vocabulary size (default: 100000).",
    )
    args = parser.parse_args()

    run_tfidf_baselines(
        text_col=args.text_col,
        representation=args.representation,
        target_outlet=args.target_outlet,
        max_features=args.max_features,
    )


if __name__ == "__main__":
    main()