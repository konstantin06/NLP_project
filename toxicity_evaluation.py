"""Threshold selection and metrics for the same operating point across slices."""

import math

import numpy as np
from sklearn.metrics import average_precision_score


def choose_recall_threshold(labels, probabilities, target_recall):
    if not 0 < target_recall <= 1:
        raise ValueError("The target recall must be in (0, 1].")
    positive_scores = probabilities[labels]
    if positive_scores.size == 0:
        raise ValueError("Threshold selection requires toxic examples on validation.")
    required = math.ceil(target_recall * positive_scores.size)
    index = positive_scores.size - required
    return float(np.partition(positive_scores, index)[index])


def classification_metrics(labels, probabilities, predicted):
    toxic = int(np.count_nonzero(labels))
    non_toxic = int(labels.size - toxic)
    tp = int(np.count_nonzero(predicted & labels))
    fp = int(np.count_nonzero(predicted & ~labels))
    fn = toxic - tp
    return {
        "rows": int(labels.size), "toxic": toxic, "non_toxic": non_toxic,
        "tp": tp, "fp": fp, "tn": non_toxic - fp, "fn": fn,
        "recall": tp / toxic if toxic else None,
        "fpr": fp / non_toxic if non_toxic else None,
        "fnr": fn / toxic if toxic else None,
        "average_precision": float(average_precision_score(labels, probabilities)) if toxic else None,
    }


def evaluate_slices(labels, probabilities, threshold, membership, groups):
    predicted = probabilities >= threshold
    slices = {}
    for column, group in enumerate(groups):
        group_status = membership[:, column]
        mentioned = group_status == 1
        complement = group_status == 0
        group_metrics = classification_metrics(labels[mentioned], probabilities[mentioned], predicted[mentioned])
        complement_metrics = classification_metrics(labels[complement], probabilities[complement], predicted[complement])
        group_fpr, complement_fpr = group_metrics["fpr"], complement_metrics["fpr"]
        gap = group_fpr - complement_fpr if group_fpr is not None and complement_fpr is not None else None
        slices[group] = {
            "mentioned": group_metrics,
            "known_complement": complement_metrics,
            "unknown_identity_rows": int(np.count_nonzero(group_status == -1)),
            "fpr_gap_vs_known_complement": gap,
        }

    fprs = [group["mentioned"]["fpr"] for group in slices.values() if group["mentioned"]["fpr"] is not None]
    return {
        "overall": classification_metrics(labels, probabilities, predicted),
        "groups": slices,
        "fpr_gap_max_minus_min": max(fprs) - min(fprs) if len(fprs) >= 2 else None,
    }
