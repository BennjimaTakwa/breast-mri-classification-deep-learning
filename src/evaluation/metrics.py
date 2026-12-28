"""Scores used to compare the models, per image and per breast."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

LABELS = [0, 1, 2, 3]
NAMES = ["ACR2", "ACR3", "ACR4", "ACR5"]


def compute_metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict:
    """Compare the most probable category with the true one."""
    predictions = probabilities.argmax(axis=1)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels, predictions, labels=LABELS, average=None, zero_division=0
    )
    return {
        "accuracy": float((labels == predictions).mean()),
        "macro_f1": float(f1.mean()),
        "weighted_f1": float(
            f1_score(labels, predictions, labels=LABELS, average="weighted", zero_division=0)
        ),
        "per_category": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "count": int(support[i]),
            }
            for i, name in enumerate(NAMES)
        },
        # Rows: true category. Columns: predicted category.
        "confusion_matrix": confusion_matrix(labels, predictions, labels=LABELS).tolist(),
    }


def average_per_breast(
    images: pd.DataFrame, labels: np.ndarray, probabilities: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Give one prediction per breast: the average over all its images."""
    table = pd.DataFrame(probabilities)
    table["label"] = labels
    table["breast_id"] = images["breast_id"].to_numpy()
    breasts = table.groupby("breast_id").mean()
    return breasts["label"].to_numpy().astype(int), breasts[LABELS].to_numpy()
