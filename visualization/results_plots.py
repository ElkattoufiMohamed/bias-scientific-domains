"""
Utility plotting helpers for the experimental study.

These are thin wrappers around Matplotlib to keep visual generation consistent
across notebooks and scripts.
"""

from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns


def plot_dr_comparison(dr_scores: Dict[str, float], title: str = "DR Score Comparison"):
    labels = list(dr_scores.keys())
    values = [dr_scores[k] for k in labels]
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(labels, values, color=sns.color_palette("Set2", len(labels)))
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, height, f"{height:.3f}", ha="center", va="bottom")
    ax.set_ylabel("DR Score")
    ax.set_title(title)
    plt.tight_layout()
    return fig
