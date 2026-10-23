"""Dependency-free binary evaluation: female=0, male=1, scores=P(male)."""

from __future__ import annotations

import math
from numbers import Real


COUNT_METRICS = ("tp", "fp", "fn", "tn", "n", "female_support", "male_support")
RATE_METRICS = ("accuracy", "balanced_accuracy", "precision", "sensitivity",
                "specificity", "f1", "auc_roc")


def _probability(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number in [0, 1]")
    try:
        result = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number in [0, 1]") from exc
    if not math.isfinite(result) or not 0 <= result <= 1:
        raise ValueError(f"{name} must be a finite real number in [0, 1]")
    return result


def _rank_auc(labels: list, probabilities: list[float], positives: int,
              negatives: int) -> float:
    """Count positive/negative wins; tied pairs contribute half a win.

    Sorting dominates runtime (O(n log n)); doubled wins stay integer until
    the final division, including when a whole tie group is encountered.
    """
    ranked = sorted(zip(probabilities, labels))
    negatives_before = doubled_wins = index = 0
    while index < len(ranked):
        end = index
        group_positives = 0
        while end < len(ranked) and ranked[end][0] == ranked[index][0]:
            group_positives += int(ranked[end][1])
            end += 1
        group_negatives = end - index - group_positives
        doubled_wins += group_positives * (2 * negatives_before + group_negatives)
        negatives_before += group_negatives
        index = end
    return doubled_wins / (2 * positives * negatives)


def binary_metrics(labels, probabilities, threshold=0.5) -> dict:
    """Evaluate nonempty binary labels and P(male) scores without side effects.

    Labels must be real numeric 0 or 1 (including 0.0/1.0 from BCE batches),
    never booleans. Probabilities and threshold must be finite real numbers
    in [0, 1]; strings and booleans are rejected. Inputs may be iterables.
    Predictions use ``score >= threshold``; AUC always uses the raw scores.

    Undefined values are None, not NaN, and only undefined metrics appear in
    ``undefined_reasons``. F1 uses 2*TP/(2*TP+FP+FN): zero is a valid score
    when there are errors, even if precision or sensitivity is undefined.
    Balanced accuracy requires both class recalls; AUC requires both classes.
    """
    cutoff = _probability(threshold, "threshold")
    try:
        truth, scores = list(labels), list(probabilities)
    except TypeError as exc:
        raise ValueError("labels and probabilities must be iterables") from exc
    if len(truth) != len(scores):
        raise ValueError("labels and probabilities must have the same length")
    if not truth:
        raise ValueError("labels and probabilities must be nonempty")
    for index, label in enumerate(truth):
        if (isinstance(label, bool) or not isinstance(label, Real)
                or label not in (0, 1)):
            raise ValueError(f"labels[{index}] must be numeric 0 or 1, not bool")
    scores = [_probability(score, f"probabilities[{index}]")
              for index, score in enumerate(scores)]

    tp = fp = fn = tn = 0
    for label, score in zip(truth, scores):
        if score >= cutoff:
            if label == 1:
                tp += 1
            else:
                fp += 1
        elif label == 1:
            fn += 1
        else:
            tn += 1
    male, female = tp + fn, tn + fp
    reasons = {}

    def ratio(name, numerator, denominator, reason):
        if denominator == 0:
            reasons[name] = reason
            return None
        return numerator / denominator

    precision = ratio("precision", tp, tp + fp, "No predicted male samples (TP+FP=0)")
    sensitivity = ratio("sensitivity", tp, male, "No male labels (TP+FN=0)")
    specificity = ratio("specificity", tn, female, "No female labels (TN+FP=0)")
    if sensitivity is None or specificity is None:
        balanced_accuracy = None
        reasons["balanced_accuracy"] = "Both female and male labels are required"
    else:
        balanced_accuracy = (sensitivity + specificity) / 2
    f1 = ratio("f1", 2 * tp, 2 * tp + fp + fn,
               "No male labels or predicted male samples (2*TP+FP+FN=0)")
    if male and female:
        auc = _rank_auc(truth, scores, male, female)
    else:
        auc = None
        reasons["auc_roc"] = "Both female and male labels are required"
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": len(truth),
        "female_support": female, "male_support": male,
        "accuracy": (tp + tn) / len(truth), "balanced_accuracy": balanced_accuracy,
        "precision": precision, "sensitivity": sensitivity, "specificity": specificity,
        "f1": f1, "auc_roc": auc, "undefined_reasons": reasons,
    }
