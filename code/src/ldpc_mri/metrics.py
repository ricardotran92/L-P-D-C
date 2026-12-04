"""Application-level metrics.

Undecodable images carry the prediction -1, which never equals a true label:
they lower accuracy and the recall of their true class, so macro-F1 reflects
end-to-end (link + decoder + classifier) performance.
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score


def task_metrics(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> dict[str, float]:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return {
        "accuracy": float(np.mean(y_true == y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, labels=list(range(num_classes)),
                                   average="macro", zero_division=0)),
        "decodable_rate": float(np.mean(y_pred >= 0)),
    }
