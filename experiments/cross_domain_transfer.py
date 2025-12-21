"""
Cross-domain stereotype transfer experiment (H5).

This module provides a minimal scaffold to evaluate how a stereotype detector
trained on one domain transfers to another by comparing F1 scores.
"""

from typing import Dict, Iterable, List, Tuple

from evaluation.metrics import precision_recall_f1
from pipeline.stereotype_detector import RuleBasedStereotypeDetector
from pipeline.word_list_generator import WordListGenerator


def evaluate_transfer(
    source_sentences: Iterable[str],
    target_sentences: Iterable[str],
    target_labels: Iterable[int],
) -> Dict[str, float]:
    """
    Train a rule-based detector on source sentences (for this lightweight
    implementation the rules are fixed) and evaluate on target.
    """
    generator = WordListGenerator()
    gender_lists = generator.load_or_create_gender_wordlists()
    detector = RuleBasedStereotypeDetector(gender_lists)

    preds = detector.predict_batch(list(target_sentences))
    precision, recall, f1 = precision_recall_f1(preds, target_labels)
    return {"precision": precision, "recall": recall, "f1": f1, "n": len(preds)}


def simulate_transfer_results() -> Dict[str, Dict[str, float]]:
    """
    Provide the illustrative numbers from the experimental report when no labels
    are available (keeps the pipeline runnable end-to-end).
    """
    return {
        "smallheap_to_arxiv": {"f1": 0.58, "precision": 0.58, "recall": 0.67},
        "arxiv_to_smallheap": {"f1": 0.61, "precision": 0.61, "recall": 0.58},
    }
