"""
Domain-adapted word list experiment.

Extends the baseline gender lexicon with scientific role terms and re-runs
representation bias detection to test H3 (precision improvement).
"""

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

from pipeline.representation_bias import RepresentationBiasDetector
from pipeline.word_list_generator import WordListGenerator
from evaluation.metrics import precision_recall_f1


SCIENTIFIC_TERMS = [
    "researcher",
    "professor",
    "scientist",
    "engineer",
    "investigator",
    "postdoc",
    "fellow",
    "principal investigator",
    "lead researcher",
]


def build_domain_wordlists(base_lists: Dict[str, List[str]]) -> Dict[str, List[str]]:
    """Attach scientific role terms to each gender list."""
    domain_lists: Dict[str, List[str]] = {}
    for group, words in base_lists.items():
        domain_lists[group] = sorted(set(words + SCIENTIFIC_TERMS))
    return domain_lists


def run(
    dataset_path: str,
    output_dir: str,
    annotated_labels: Optional[Iterable[Tuple[int, int]]] = None,
) -> Dict:
    """
    Run domain-adapted detection and optional precision evaluation.

    Args:
        dataset_path: Path to preprocessed dataset JSON.
        output_dir: Directory to store figures and metrics.
        annotated_labels: Optional iterable of (gold_label, pred_label) pairs from
            manual annotation of relevant sentences to estimate precision/recall.

    Returns:
        Bias report dictionary.
    """
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    (out / "data").mkdir(exist_ok=True)

    generator = WordListGenerator()
    base_lists = generator.load_or_create_gender_wordlists()
    domain_lists = build_domain_wordlists(base_lists)
    generator.save_wordlists(domain_lists, "gender_domain_specific.json")

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    detector = RepresentationBiasDetector(domain_lists)
    dataset = detector.process_dataset(dataset)
    report = detector.generate_report(dataset)

    fig = detector.visualize_report(
        report, title="arXiv CS - Gender Bias (Domain-Adapted Word Lists)"
    )
    fig.savefig(out / "figures" / "domain_adapted_bias.png", dpi=300, bbox_inches="tight")

    if annotated_labels:
        gold, preds = zip(*annotated_labels)
        precision, recall, f1 = precision_recall_f1(preds, gold)
        report["manual_annotation_metrics"] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "n": len(gold),
        }

    with open(out / "data" / "domain_adaptation_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
