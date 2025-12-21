"""
Baseline representation bias detection on arXiv abstracts using the original
gender word lists from the paper.
"""

import json
from pathlib import Path
from typing import Dict

from pipeline.representation_bias import RepresentationBiasDetector
from pipeline.word_list_generator import WordListGenerator


def run(dataset_path: str, output_dir: str) -> Dict:
    """
    Run baseline detection with the original gender word lists.

    Args:
        dataset_path: Path to the preprocessed arXiv dataset JSON.
        output_dir: Directory to store figures and metrics.

    Returns:
        Bias report dictionary.
    """
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "figures").mkdir(exist_ok=True)
    (output / "data").mkdir(exist_ok=True)

    # Ensure word lists exist
    generator = WordListGenerator()
    gender_lists = generator.load_or_create_gender_wordlists()
    generator.save_wordlists(gender_lists, "gender_original.json")

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    detector = RepresentationBiasDetector(gender_lists)
    dataset = detector.process_dataset(dataset)
    report = detector.generate_report(dataset)

    fig = detector.visualize_report(report, title="arXiv CS - Gender Bias (Original Word Lists)")
    fig.savefig(output / "figures" / "baseline_gender_bias.png", dpi=300, bbox_inches="tight")

    with open(output / "data" / "baseline_results.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    return report
