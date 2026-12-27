"""Metrics shared by Kaggle and laptop code. Only numpy + scikit-learn (no torch)."""
from __future__ import annotations

import numpy as np


def qwk(y_true, y_pred) -> float:
    from sklearn.metrics import cohen_kappa_score
    return float(cohen_kappa_score(y_true, y_pred, weights="quadratic"))


def summary_metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    """Headline numbers for one model on one test set."""
    from sklearn.metrics import roc_auc_score, recall_score, f1_score, precision_score
    preds = probs.argmax(1)
    referable = (labels >= 2).astype(int)
    f1 = lambda avg: float(f1_score(labels, preds, labels=range(5), average=avg, zero_division=0))
    out = {
        "n": int(len(labels)),
        "qwk": qwk(labels, preds),
        "accuracy": float((preds == labels).mean()),
        "f1_macro": f1("macro"),          # every grade counts equally (fair to rare grades)
        "f1_weighted": f1("weighted"),    # weighted by how common each grade is
        "f1_micro": f1("micro"),          # = accuracy for single-label problems
        "precision_macro": float(precision_score(labels, preds, labels=range(5), average="macro", zero_division=0)),
        "recall_macro": float(recall_score(labels, preds, labels=range(5), average="macro", zero_division=0)),
        "referable_auc": float("nan"),
        "referable_sensitivity": float("nan"),
        "referable_specificity": float("nan"),
    }
    if 0 < referable.sum() < len(referable):
        out["referable_auc"] = float(roc_auc_score(referable, probs[:, 2:].sum(1)))
        pred_ref = (preds >= 2).astype(int)
        out["referable_sensitivity"] = float(recall_score(referable, pred_ref))
        out["referable_specificity"] = float(recall_score(1 - referable, 1 - pred_ref))
    for g in range(5):
        m = labels == g
        out[f"recall_g{g}"] = float((preds[m] == g).mean()) if m.any() else float("nan")
    return out
