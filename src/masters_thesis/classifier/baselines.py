"""
Experiment 1: Traditional Machine Learning Baselines (TF-IDF + Linear / Naive Bayes Models)
Supports both 10-class outlet attribution and one-vs-rest binary outlet detection.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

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


def _get_top_ngrams_per_class(
    clf: Any,
    feature_names: np.ndarray,
    classes: np.ndarray,
    top_k: int = 15,
) -> dict[str, list[str]]:
    """Extract top_k highest-weight n-grams per class."""
    weights = clf.coef_ if hasattr(clf, "coef_") else clf.feature_log_prob_
    # For binary linear models, coef_ has shape (1, n_features) corresponding to positive class (1)
    if weights.shape[0] == 1 and len(classes) == 2:
        top_ids = weights[0].argsort()[-top_k:][::-1]
        return {str(classes[1]): feature_names[top_ids].tolist()}

    top_features: dict[str, list[str]] = {}
    for idx, label in enumerate(classes):
        top_ids = weights[idx].argsort()[-top_k:][::-1]
        top_features[str(label)] = feature_names[top_ids].tolist()
    return top_features


def run_tfidf_baselines(
    text_col: str = "text_masked",
    representation: str = "full_512",
    target_outlet: str | None = None,
    max_features: int = 100_000,
    ngram_range: tuple[int, int] = (1, 2),
) -> pd.DataFrame:
    """
    Train and evaluate TF-IDF + Multinomial Naive Bayes, Logistic Regression, and Linear SVM.
    When `target_outlet` is None, trains 10-class outlet classifiers; when specified (e.g. 'VG'),
    trains balanced one-vs-rest binary outlet detectors.
    """
    task_tag = f"binary_{target_outlet}" if target_outlet else "multiclass_10outlets"
    exp_dir = get_results_dir(f"exp1_tfidf_baselines/{task_tag}")
    cols = ["source", "archive_year", text_col]

    print(f"Loading splits ({task_tag}, column='{text_col}', representation='{representation}')...")
    df_train = load_split("train", columns=cols)
    df_val = load_split("val", columns=cols)
    df_test = load_split("test", columns=cols)

    print("Extracting input text representations...")
    X_train_txt = extract_representation(df_train, representation=representation, text_col=text_col)
    X_val_txt = extract_representation(df_val, representation=representation, text_col=text_col)
    X_test_txt = extract_representation(df_test, representation=representation, text_col=text_col)

    y_train = encode_targets(df_train["source"], target_outlet=target_outlet)
    y_val = encode_targets(df_val["source"], target_outlet=target_outlet)
    y_test = encode_targets(df_test["source"], target_outlet=target_outlet)

    print(f"Fitting TF-IDF vectorizer (ngram_range={ngram_range}, max_features={max_features:,})...")
    vec = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
    )
    X_train = vec.fit_transform(X_train_txt)
    X_val = vec.transform(X_val_txt)
    X_test = vec.transform(X_test_txt)
    feature_names = vec.get_feature_names_out()

    class_weight = "balanced" if target_outlet is not None else None
    models: dict[str, Any] = {
        "tfidf_naive_bayes": MultinomialNB(alpha=0.1),
        "tfidf_logistic_regression": LogisticRegression(
            max_iter=1000, C=1.0, class_weight=class_weight, random_state=42
        ),
        "tfidf_linear_svm": LinearSVC(
            C=0.5, class_weight=class_weight, random_state=42
        ),
    }

    summary_rows: list[dict[str, Any]] = []

    for model_name, clf in models.items():
        print(f"\n--- Training {model_name} ({task_tag}) ---")
        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_seconds = round(time.perf_counter() - t0, 2)

        val_pred = clf.predict(X_val)
        test_pred = clf.predict(X_test)
        top_ngrams = _get_top_ngrams_per_class(clf, feature_names, clf.classes_, top_k=15)

        val_preds_df = pd.DataFrame({"source": df_val["source"], "y_true": y_val, "y_pred": val_pred})
        test_preds_df = pd.DataFrame({"source": df_test["source"], "y_true": y_test, "y_pred": test_pred})

        val_pos_score: np.ndarray | None = None
        test_pos_score: np.ndarray | None = None

        if hasattr(clf, "predict_proba"):
            val_probs = clf.predict_proba(X_val)
            test_probs = clf.predict_proba(X_test)
            if target_outlet is not None:
                val_pos_score = val_probs[:, 1]
                test_pos_score = test_probs[:, 1]
                val_preds_df["score_pos"] = val_pos_score.astype(np.float32)
                test_preds_df["score_pos"] = test_pos_score.astype(np.float32)
            else:
                for i, lbl in enumerate(clf.classes_):
                    val_preds_df[f"prob_{lbl}"] = val_probs[:, i].astype(np.float32)
                    test_preds_df[f"prob_{lbl}"] = test_probs[:, i].astype(np.float32)
        elif hasattr(clf, "decision_function"):
            val_scores = clf.decision_function(X_val)
            test_scores = clf.decision_function(X_test)
            if target_outlet is not None:
                val_pos_score = val_scores
                test_pos_score = test_scores
                val_preds_df["score_pos"] = val_pos_score.astype(np.float32)
                test_preds_df["score_pos"] = test_pos_score.astype(np.float32)
            else:
                for i, lbl in enumerate(clf.classes_):
                    val_preds_df[f"score_{lbl}"] = val_scores[:, i].astype(np.float32)
                    test_preds_df[f"score_{lbl}"] = test_scores[:, i].astype(np.float32)

        if target_outlet is None:
            val_metrics = evaluate_multiclass_predictions(y_val, val_pred, labels=OUTLET_LABELS)
            test_metrics = evaluate_multiclass_predictions(y_test, test_pred, labels=OUTLET_LABELS)
            primary_metric_name = "macro_f1"
        else:
            val_metrics = evaluate_binary_predictions(
                y_val, val_pred, y_score=val_pos_score, target_outlet=target_outlet
            )
            test_metrics = evaluate_binary_predictions(
                y_test, test_pred, y_score=test_pos_score, target_outlet=target_outlet
            )
            primary_metric_name = "positive_f1"

        print(
            f"  VAL  {primary_metric_name}: {val_metrics[primary_metric_name]:.4f} | Acc: {val_metrics['accuracy']:.4f}\n"
            f"  TEST {primary_metric_name}: {test_metrics[primary_metric_name]:.4f} | Acc: {test_metrics['accuracy']:.4f} "
            f"(fit in {train_seconds}s)"
        )

        run_dir = exp_dir / f"{model_name}_{text_col}_{representation}"
        save_run_artifacts(
            run_dir=run_dir,
            config={
                "experiment": "exp1_tfidf_baselines",
                "task": task_tag,
                "target_outlet": target_outlet,
                "model": model_name,
                "text_col": text_col,
                "representation": representation,
                "max_features": max_features,
                "ngram_range": list(ngram_range),
                "train_seconds": train_seconds,
            },
            val_metrics=val_metrics,
            test_metrics=test_metrics,
            val_preds_df=val_preds_df,
            test_preds_df=test_preds_df,
            extra_artifacts={"top_15_ngrams": top_ngrams},
        )

        summary_rows.append({
            "task": task_tag,
            "model": model_name,
            "text_col": text_col,
            "representation": representation,
            f"val_{primary_metric_name}": val_metrics[primary_metric_name],
            "val_accuracy": val_metrics["accuracy"],
            f"test_{primary_metric_name}": test_metrics[primary_metric_name],
            "test_accuracy": test_metrics["accuracy"],
            "train_seconds": train_seconds,
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_path = exp_dir / f"summary_{text_col}_{representation}.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSaved Experiment 1 summary -> {summary_path}")
    print(summary_df.to_string(index=False))
    return summary_df