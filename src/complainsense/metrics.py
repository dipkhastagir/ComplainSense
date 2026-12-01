"""Evaluation helpers."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def percent(value: float) -> float:
    return round(float(value) * 100, 2)


def classification_scores(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """Accuracy and weighted precision, recall and F1, in percent."""
    return {
        "acc": percent(accuracy_score(y_true, y_pred)),
        "prec": percent(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "rec": percent(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
        "f1": percent(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def per_class_scores(confusion: np.ndarray, classes) -> list:
    """Precision, recall and F1 for each class from a confusion matrix."""
    rows = []
    for i, name in enumerate(classes):
        precision = confusion[i, i] / confusion[:, i].sum()
        recall = confusion[i, i] / confusion[i].sum()
        f1 = 2 * precision * recall / (precision + recall)
        rows.append({"category": name, "precision": percent(precision),
                     "recall": percent(recall), "f1": percent(f1)})
    return rows
