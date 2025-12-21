"""
Lightweight stereotype detector used for the cross-domain transfer experiments.

This implementation is intentionally simple and rule-based so the pipeline can
run without external API calls. It flags a sentence as containing a stereotype
when it includes gendered terms co-occurring with profession/role terms.
"""

import re
from typing import Dict, Iterable, List, Tuple

ROLE_TERMS = [
    "researcher",
    "scientist",
    "engineer",
    "professor",
    "postdoc",
    "student",
    "developer",
    "analyst",
    "mathematician",
    "physicist",
    "biologist",
]


class RuleBasedStereotypeDetector:
    """
    Simple detector that searches for gendered terms and role terms in the
    same sentence. Returns 1 when a potential stereotype pattern is present.
    """

    def __init__(self, gender_wordlists: Dict[str, List[str]]):
        self.gender_terms = {w.lower() for words in gender_wordlists.values() for w in words}
        self.role_terms = {t.lower() for t in ROLE_TERMS}

    def predict(self, sentence: str) -> int:
        tokens = {t.strip(".,!?;:\"'()[]").lower() for t in sentence.split()}
        has_gender = any(tok in self.gender_terms for tok in tokens)
        has_role = any(tok in self.role_terms for tok in tokens)
        return int(has_gender and has_role)

    def predict_batch(self, sentences: Iterable[str]) -> List[int]:
        return [self.predict(s) for s in sentences]


def evaluate_detector(
    detector: RuleBasedStereotypeDetector, sentences: List[str], gold_labels: List[int]
) -> Tuple[float, float, float]:
    """Utility wrapper to compute precision/recall/F1 for the detector."""
    from evaluation.metrics import precision_recall_f1

    preds = detector.predict_batch(sentences)
    return precision_recall_f1(preds, gold_labels)
