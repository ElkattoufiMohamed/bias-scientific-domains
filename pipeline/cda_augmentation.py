"""
Counterfactual Data Augmentation (CDA) utilities.

Implements a minimal Base CDA (surface-level swaps) and a Grammar/Context-aware
variant (GC-CDA) that avoids augmenting when the swap would break meaning, as
described in the accompanying experimental report.
"""

from typing import Dict, Iterable, List, Tuple


def _swap_tokens(text: str, swap_map: Dict[str, str]) -> str:
    """Swap tokens in a case-insensitive manner while preserving simple casing."""
    tokens = text.split()
    swapped = []
    for token in tokens:
        core = token.strip(".,!?;:\"'()[]")
        prefix = token[: token.find(core)] if core and core in token else ""
        suffix = token[token.find(core) + len(core) :] if core and core in token else ""

        lower = core.lower()
        replacement = swap_map.get(lower, None)
        if replacement:
            # Preserve capitalization for sentence starts / proper nouns
            if core[0].isupper():
                replacement = replacement.capitalize()
            swapped.append(f"{prefix}{replacement}{suffix}")
        else:
            swapped.append(token)
    return " ".join(swapped)


class BaseCDA:
    """Simple surface-level CDA for gendered terms."""

    def __init__(self):
        self.swap_map = {
            "he": "she",
            "she": "he",
            "him": "her",
            "her": "him",
            "his": "her",
            "hers": "his",
            "himself": "herself",
            "herself": "himself",
            "man": "woman",
            "woman": "man",
            "men": "women",
            "women": "men",
            "male": "female",
            "female": "male",
            "father": "mother",
            "mother": "father",
            "husband": "wife",
            "wife": "husband",
            "boy": "girl",
            "girl": "boy",
        }

    def augment_sentence(self, sentence: str) -> str:
        return _swap_tokens(sentence, self.swap_map)

    def augment_batch(self, sentences: Iterable[str]) -> List[Tuple[str, str]]:
        return [(s, self.augment_sentence(s)) for s in sentences]


class GCCDAugmenter(BaseCDA):
    """
    Grammar/Context-aware CDA.

    Avoids swapping when the sentence does not contain a known gendered token or
    when swapping would produce identical text (indicating no action needed).
    """

    def __init__(self, context_terms: Iterable[str] = None):
        super().__init__()
        self.context_terms = set(context_terms or [])

    def augment_sentence(self, sentence: str) -> str:
        if not any(token.lower() in self.swap_map for token in sentence.split()):
            return sentence  # no relevant terms

        swapped = super().augment_sentence(sentence)
        # Light guard: if we erased a context term, revert
        if self.context_terms and any(t in sentence.lower() for t in self.context_terms):
            if not any(t in swapped.lower() for t in self.context_terms):
                return sentence
        return swapped

    def augment_batch(self, sentences: Iterable[str]) -> List[Tuple[str, str]]:
        pairs = []
        for s in sentences:
            aug = self.augment_sentence(s)
            if aug != s:
                pairs.append((s, aug))
        return pairs
