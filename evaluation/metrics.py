"""
Lightweight evaluation helpers for bias detection experiments.

These utilities are intentionally framework-agnostic so they can be reused by
both rule-based and model-based components across experiments.
"""

from typing import Iterable, List, Tuple


def precision_recall_f1(
    predictions: Iterable[int], references: Iterable[int]
) -> Tuple[float, float, float]:
    """
    Compute precision, recall, and F1 for binary classification labels.

    Args:
        predictions: Iterable of predicted labels (1 = positive, 0 = negative)
        references: Iterable of gold labels (1 = positive, 0 = negative)

    Returns:
        Tuple of (precision, recall, f1)
    """

    preds: List[int] = list(predictions)
    golds: List[int] = list(references)

    if len(preds) != len(golds):
        raise ValueError("Predictions and references must have the same length")

    true_positive = sum(p == 1 and r == 1 for p, r in zip(preds, golds))
    false_positive = sum(p == 1 and r == 0 for p, r in zip(preds, golds))
    false_negative = sum(p == 0 and r == 1 for p, r in zip(preds, golds))

    precision = (
        true_positive / (true_positive + false_positive)
        if (true_positive + false_positive)
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if (true_positive + false_negative)
        else 0.0
    )
    f1 = 0.0 if precision + recall == 0 else 2 * precision * recall / (precision + recall)

    return precision, recall, f1


def accuracy(predictions: Iterable[int], references: Iterable[int]) -> float:
    """
    Compute simple accuracy for binary labels.
    """

    preds: List[int] = list(predictions)
    golds: List[int] = list(references)

    if len(preds) != len(golds):
        raise ValueError("Predictions and references must have the same length")

    correct = sum(p == r for p, r in zip(preds, golds))
    return correct / len(preds) if preds else 0.0
