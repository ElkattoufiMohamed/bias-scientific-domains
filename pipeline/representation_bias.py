"""
Representation Bias Measurement using Demographic Representation (DR) Score
Implements the methodology from the paper
"""

import json
import numpy as np
from typing import Dict, List, Tuple
from collections import defaultdict
import matplotlib.pyplot as plt
import seaborn as sns

class RepresentationBiasDetector:
    """Detect and measure representation bias in text datasets"""
    
    def __init__(self, word_lists: Dict[str, List[str]]):
        """
        Initialize detector with word lists per demographic group
        
        Args:
            word_lists: Dictionary mapping group names to lists of category labels
                       e.g., {'male': ['he', 'him', ...], 'female': ['she', 'her', ...]}
        """
        self.word_lists = word_lists
        self.groups = list(word_lists.keys())
        
        # Create lowercase lookup for case-insensitive matching
        self.word_to_group = {}
        for group, words in word_lists.items():
            for word in words:
                self.word_to_group[word.lower()] = group
    
    def detect_group_words(self, sentence: str) -> Dict[str, List[str]]:
        """
        Identify which group words appear in a sentence
        
        Args:
            sentence: Text to analyze
            
        Returns:
            Dictionary mapping group names to lists of found words
        """
        words = sentence.lower().split()
        found_words = defaultdict(list)
        
        for word in words:
            # Remove punctuation
            clean_word = word.strip('.,!?;:()[]"\'')
            
            if clean_word in self.word_to_group:
                group = self.word_to_group[clean_word]
                found_words[group].append(clean_word)
        
        return dict(found_words)
    
    def process_dataset(self, dataset: Dict) -> Dict:
        """
        Process entire dataset and annotate sentences with group information
        
        Args:
            dataset: Dataset dictionary with documents and sentences
            
        Returns:
            Updated dataset with annotations
        """
        total_counts = defaultdict(int)
        relevant_sentences = 0
        
        for doc in dataset['documents']:
            for sentence in doc['sentences']:
                # Detect group words
                found_words = self.detect_group_words(sentence['sent_text'])
                
                # Update sentence metadata
                sentence['words_per_group'] = found_words
                sentence['counts_per_group'] = {
                    group: len(words) for group, words in found_words.items()
                }
                sentence['relevant_sentence'] = len(found_words) > 0
                
                # Update totals
                if sentence['relevant_sentence']:
                    relevant_sentences += 1
                    for group, count in sentence['counts_per_group'].items():
                        total_counts[group] += count
        
        # Add dataset-level statistics
        dataset['bias_statistics'] = {
            'total_counts_per_group': dict(total_counts),
            'relevant_sentences': relevant_sentences,
            'total_sentences': dataset['num_sentences'],
            'relevance_rate': relevant_sentences / dataset['num_sentences']
        }
        
        return dataset
    
    def calculate_dr_score(self, counts_per_group: Dict[str, int]) -> float:
        """
        Calculate Demographic Representation (DR) score
        
        DR = 0.5 * Σ |count_i / total - 1/M|
        
        where M is the number of groups. DR ∈ [0, (M-1)/M]
        Lower scores indicate more balanced representation.
        
        Args:
            counts_per_group: Dictionary of counts per group
            
        Returns:
            DR score
        """
        # Ensure all groups are represented (even with 0 counts)
        counts = {group: counts_per_group.get(group, 0) for group in self.groups}
        
        total = sum(counts.values())
        if total == 0:
            return 0.0
        
        M = len(self.groups)
        uniform_prob = 1.0 / M
        
        dr_score = 0.5 * sum(
            abs(count / total - uniform_prob) 
            for count in counts.values()
        )
        
        return dr_score
    
    def get_bias_direction(self, counts_per_group: Dict[str, int]) -> str:
        """
        Identify which group is over-represented
        
        Args:
            counts_per_group: Dictionary of counts per group
            
        Returns:
            Name of over-represented group
        """
        if not counts_per_group:
            return "None"
        return max(counts_per_group.items(), key=lambda x: x[1])[0]
    
    def generate_report(self, dataset: Dict) -> Dict:
        """
        Generate comprehensive bias report
        
        Args:
            dataset: Processed dataset with annotations
            
        Returns:
            Report dictionary with metrics and visualizations data
        """
        stats = dataset['bias_statistics']
        counts = stats['total_counts_per_group']
        
        dr_score = self.calculate_dr_score(counts)
        bias_direction = self.get_bias_direction(counts)
        
        # Calculate max possible DR for this number of groups
        M = len(self.groups)
        max_dr = (M - 1) / M
        
        report = {
            'dr_score': dr_score,
            'dr_score_normalized': dr_score / max_dr,  # Scale to [0, 1]
            'bias_direction': bias_direction,
            'counts_per_group': counts,
            'percentages': {
                group: count / sum(counts.values()) * 100 
                for group, count in counts.items()
            },
            'relevant_sentences': stats['relevant_sentences'],
            'total_sentences': stats['total_sentences'],
            'coverage': stats['relevance_rate'] * 100,
            'max_dr': max_dr,
            'num_groups': M
        }
        
        return report
    
    def visualize_report(self, report: Dict, title: str = "Representation Bias Analysis"):
        """
        Create visualization of bias metrics
        
        Args:
            report: Report dictionary from generate_report()
            title: Plot title
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        
        # Plot 1: Count distribution
        groups = list(report['counts_per_group'].keys())
        counts = list(report['counts_per_group'].values())
        
        axes[0].bar(groups, counts, color=sns.color_palette("husl", len(groups)))
        axes[0].set_title('Word Counts per Group')
        axes[0].set_ylabel('Count')
        axes[0].tick_params(axis='x', rotation=45)
        
        # Plot 2: Percentage distribution
        percentages = list(report['percentages'].values())
        uniform = 100 / len(groups)
        
        x = np.arange(len(groups))
        width = 0.35
        
        axes[1].bar(x - width/2, percentages, width, label='Actual', 
                   color=sns.color_palette("husl", len(groups)))
        axes[1].bar(x + width/2, [uniform] * len(groups), width, 
                   label='Uniform', alpha=0.5, color='gray')
        axes[1].set_title('Distribution vs Uniform')
        axes[1].set_ylabel('Percentage (%)')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(groups, rotation=45)
        axes[1].legend()
        
        # Plot 3: DR Score gauge
        dr_normalized = report['dr_score_normalized']
        
        # Create a gauge-like visualization
        axes[2].barh(['DR Score'], [dr_normalized], color='red' if dr_normalized > 0.5 else 'orange')
        axes[2].set_xlim(0, 1)
        axes[2].set_title(f'DR Score: {report["dr_score"]:.4f}\n(Normalized: {dr_normalized:.2f})')
        axes[2].text(dr_normalized + 0.05, 0, f'{dr_normalized:.2%}', 
                    va='center', fontsize=12, fontweight='bold')
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def compare_datasets(self, reports: List[Tuple[str, Dict]]) -> plt.Figure:
        """
        Compare DR scores across multiple datasets
        
        Args:
            reports: List of (name, report) tuples
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 6))
        
        names = [name for name, _ in reports]
        dr_scores = [report['dr_score'] for _, report in reports]
        
        colors = sns.color_palette("Set2", len(reports))
        bars = ax.bar(names, dr_scores, color=colors)
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
        
        ax.set_ylabel('DR Score', fontsize=12)
        ax.set_title('Representation Bias Comparison Across Datasets', fontsize=14, fontweight='bold')
        ax.set_ylim(0, max(dr_scores) * 1.2)
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        return fig


# Example usage
if __name__ == "__main__":
    # Load word lists (from paper or generated)
    with open('word_lists/gender_scientific.json', 'r') as f:
        gender_words = json.load(f)
    
    # Initialize detector
    detector = RepresentationBiasDetector(gender_words)
    
    # Load dataset
    with open('data/arxiv_processed/arxiv_cs_dataset.json', 'r') as f:
        dataset = json.load(f)
    
    # Process dataset
    print("Processing dataset for representation bias...")
    dataset = detector.process_dataset(dataset)
    
    # Generate report
    report = detector.generate_report(dataset)
    
    print("\n=== REPRESENTATION BIAS REPORT ===")
    print(f"DR Score: {report['dr_score']:.4f} (max: {report['max_dr']:.4f})")
    print(f"Bias Direction: {report['bias_direction']}")
    print(f"\nCounts per group:")
    for group, count in report['counts_per_group'].items():
        print(f"  {group}: {count} ({report['percentages'][group]:.1f}%)")
    print(f"\nCoverage: {report['coverage']:.1f}% of sentences contain demographic terms")
    
    # Visualize
    fig = detector.visualize_report(report, title="arXiv CS Dataset - Gender Bias")
    plt.savefig('results/arxiv_representation_bias.png', dpi=300, bbox_inches='tight')
    plt.show()