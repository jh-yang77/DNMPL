"""Standard OOD metrics."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _stable_cumsum(values):
    cumulative = np.cumsum(values, dtype=np.float64)
    expected = np.sum(values, dtype=np.float64)
    if not np.allclose(cumulative[-1], expected, rtol=1e-5, atol=1e-8):
        raise RuntimeError("Unstable cumulative sum")
    return cumulative


def _fpr_at_recall(labels, scores, recall_level=0.95):
    """Compute false-positive rate at the requested ID recall."""
    labels = np.asarray(labels) == 1
    order = np.argsort(scores, kind="mergesort")[::-1]
    labels = labels[order]
    scores = np.asarray(scores)[order]

    distinct = np.where(np.diff(scores))[0]
    thresholds = np.r_[distinct, labels.size - 1]
    true_positives = _stable_cumsum(labels)[thresholds]
    false_positives = 1 + thresholds - true_positives
    recall = true_positives / true_positives[-1]

    last = true_positives.searchsorted(true_positives[-1])
    recall = np.r_[recall[last::-1], 1]
    false_positives = np.r_[false_positives[last::-1], 0]
    cutoff = np.argmin(np.abs(recall - recall_level))
    return false_positives[cutoff] / np.logical_not(labels).sum()


def get_measures(id_scores, ood_scores, recall_level=0.95):
    """Return AUROC, ID-AUPR, and FPR at 95% ID recall."""
    positive = np.asarray(id_scores).reshape(-1)
    negative = np.asarray(ood_scores).reshape(-1)
    scores = np.concatenate([positive, negative])
    labels = np.concatenate(
        [np.ones(positive.size, dtype=np.int32), np.zeros(negative.size, dtype=np.int32)]
    )
    return (
        roc_auc_score(labels, scores),
        average_precision_score(labels, scores),
        _fpr_at_recall(labels, scores, recall_level),
    )
