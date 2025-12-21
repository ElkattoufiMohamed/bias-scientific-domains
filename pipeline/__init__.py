"""
Bias Detection and Mitigation Pipeline
Based on Görge et al. (2024)
"""

from .representation_bias import RepresentationBiasDetector
from .word_list_generator import WordListGenerator

__version__ = "1.0.0"
__all__ = [
    "RepresentationBiasDetector",
    "WordListGenerator",
]