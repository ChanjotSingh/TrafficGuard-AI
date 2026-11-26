"""
Model evaluation metrics and best-model selection (Chanjot Singh).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import RISK_LABELS


def evaluate_classifier(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_name: str,
    cv_f1_macro: float | None = None,
    train_time_sec: float = 0.0,
) -> dict:
    """
    Compute comprehensive classification metrics for a trained model.
    """
    y_pred = model.predict(X_test)
    labels = [0, 1, 2]

    acc = float(accuracy_score(y_test, y_pred))
    prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
    rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))

    prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))

    cm = confusion_matrix(y_test, y_pred, labels=labels).tolist()
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=labels,
        target_names=RISK_LABELS,
        output_dict=True,
        zero_division=0,
    )

    # Composite selection score: prioritizes Macro F1 (60%) + Weighted F1 (40%)
    # instead of Accuracy alone, because Severity/Risk classes are imbalanced.
    selection_score = round(0.60 * f1_macro + 0.40 * f1_weighted, 4)

    return {
        "model_name": model_name,
        "accuracy": round(acc, 4),
        "precision_macro": round(prec_macro, 4),
        "recall_macro": round(rec_macro, 4),
        "f1_macro": round(f1_macro, 4),
        "precision_weighted": round(prec_weighted, 4),
        "recall_weighted": round(rec_weighted, 4),
        "f1_weighted": round(f1_weighted, 4),
        "cv_f1_macro": round(float(cv_f1_macro), 4) if cv_f1_macro is not None else None,
        "selection_score": selection_score,
        "train_time_sec": round(train_time_sec, 2),
        "confusion_matrix": cm,
        "classification_report": report_dict,
    }


def select_best_model(metrics_list: list[dict]) -> str:
    """
    Select the best-performing model using composite Macro + Weighted F1 score
    (avoiding accuracy-only selection on imbalanced accident severity classes).
    """
    if not metrics_list:
        raise ValueError("No model metrics available to select best model.")
    best = max(metrics_list, key=lambda m: (m["selection_score"], m["f1_macro"]))
    return best["model_name"]
