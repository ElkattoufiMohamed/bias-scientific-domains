"""
Domain Coherence Score - Novel Evaluation Metric
Measures how well GC-CDA preserves scientific terminology and domain-specific meaning
This is MY ORIGINAL CONTRIBUTION to evaluate data augmentation quality in specialized domains
"""

import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
from typing import List, Dict, Tuple
from scipy.spatial.distance import cosine
import matplotlib.pyplot as plt
import seaborn as sns

class DomainCoherenceEvaluator:
    """
    Evaluate domain coherence of augmented text using SciBERT embeddings
    
    This metric addresses a key limitation in the original paper: they don't measure
    whether CDA preserves domain-specific meaning in specialized contexts.
    
    Higher scores = better preservation of scientific terminology and concepts
    """
    
    def __init__(self, model_name: str = "allenai/scibert_scivocab_uncased", load_model: bool = True):
        """
        Initialize with domain-specific BERT model
        
        Args:
            model_name: HuggingFace model identifier (default: SciBERT for scientific text)
            load_model: Set False to skip loading large weights (uses token overlap instead)
        """
        self.load_model = load_model
        if load_model:
            print(f"Loading {model_name}...")
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.eval()
            
            # Move to GPU if available
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(self.device)
            print(f"Model loaded on {self.device}")
        else:
            self.tokenizer = None
            self.model = None
            self.device = torch.device('cpu')
    
    def get_sentence_embedding(self, text: str) -> np.ndarray:
        """
        Get contextualized embedding for a sentence
        
        Args:
            text: Input sentence
            
        Returns:
            768-dimensional embedding vector
        """
        if not self.load_model:
            # Fallback: simple bag-of-words vector using token hashing
            tokens = text.lower().split()
            vec = np.zeros(128)
            for tok in tokens:
                vec[hash(tok) % 128] += 1
            norm = np.linalg.norm(vec)
            return vec / norm if norm else vec

        inputs = self.tokenizer(
            text,
            return_tensors='pt',
            truncation=True,
            max_length=512,
            padding=True
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
        
        embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()[0]
        return embedding
    
    def compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """
        Compute cosine similarity between two sentences
        
        Args:
            text1: Original sentence
            text2: Augmented sentence
            
        Returns:
            Similarity score in [0, 1] where 1 = identical meaning
        """
        emb1 = self.get_sentence_embedding(text1)
        emb2 = self.get_sentence_embedding(text2)
        
        # Cosine similarity (convert from distance to similarity)
        similarity = 1 - cosine(emb1, emb2)
        
        return max(0, similarity)  # Ensure non-negative
    
    def extract_technical_terms(self, text: str) -> List[str]:
        """
        Extract domain-specific technical terms
        
        Args:
            text: Input sentence
            
        Returns:
            List of technical terms (nouns, proper nouns, compounds)
        """
        import spacy
        nlp = spacy.load("en_core_web_sm")
        
        doc = nlp(text)
        technical_terms = []
        
        for token in doc:
            # Extract nouns and proper nouns
            if token.pos_ in ['NOUN', 'PROPN']:
                technical_terms.append(token.text.lower())
            
            # Extract compound terms (e.g., "neural network", "machine learning")
            if token.dep_ == 'compound':
                head = token.head
                technical_terms.append(f"{token.text}_{head.text}".lower())
        
        return technical_terms
    
    def compute_terminology_preservation(self, original: str, augmented: str) -> float:
        """
        Compute what fraction of technical terms are preserved
        
        Args:
            original: Original sentence
            augmented: Augmented sentence
            
        Returns:
            Preservation score in [0, 1]
        """
        original_terms = set(self.extract_technical_terms(original))
        augmented_terms = set(self.extract_technical_terms(augmented))
        
        if not original_terms:
            return 1.0  # No terms to preserve
        
        # Calculate preservation ratio
        preserved = len(original_terms & augmented_terms)
        preservation_score = preserved / len(original_terms)
        
        return preservation_score
    
    def compute_domain_coherence_score(self, 
                                       original: str, 
                                       augmented: str,
                                       weights: Dict[str, float] = None) -> Dict[str, float]:
        """
        Compute comprehensive domain coherence score
        
        This is the main contribution: a composite metric that measures:
        1. Semantic similarity (meaning preservation)
        2. Terminology preservation (technical vocabulary)
        3. Syntactic structure similarity
        
        Args:
            original: Original sentence
            augmented: Augmented sentence
            weights: Optional custom weights for components
            
        Returns:
            Dictionary with component scores and overall score
        """
        if weights is None:
            weights = {
                'semantic': 0.5,      # Most important: preserve meaning
                'terminology': 0.3,    # Preserve technical terms
                'structure': 0.2       # Preserve sentence structure
            }
        
        # Component 1: Semantic similarity
        semantic_sim = self.compute_semantic_similarity(original, augmented)
        
        # Component 2: Terminology preservation
        term_preservation = self.compute_terminology_preservation(original, augmented)
        
        # Component 3: Structural similarity (simple length-based proxy)
        len_orig = len(original.split())
        len_aug = len(augmented.split())
        structure_sim = 1 - abs(len_orig - len_aug) / max(len_orig, len_aug)
        
        # Compute weighted overall score
        overall_score = (
            weights['semantic'] * semantic_sim +
            weights['terminology'] * term_preservation +
            weights['structure'] * structure_sim
        )
        
        return {
            'semantic_similarity': semantic_sim,
            'terminology_preservation': term_preservation,
            'structural_similarity': structure_sim,
            'domain_coherence_score': overall_score,
            'components_weighted': {
                'semantic': weights['semantic'] * semantic_sim,
                'terminology': weights['terminology'] * term_preservation,
                'structure': weights['structure'] * structure_sim
            }
        }
    
    def evaluate_augmentation_batch(self, 
                                    pairs: List[Tuple[str, str]]) -> Dict[str, List[float]]:
        """
        Evaluate multiple original-augmented pairs
        
        Args:
            pairs: List of (original, augmented) tuples
            
        Returns:
            Dictionary with lists of scores for each component
        """
        results = {
            'semantic_similarity': [],
            'terminology_preservation': [],
            'structural_similarity': [],
            'domain_coherence_score': []
        }
        
        print(f"Evaluating {len(pairs)} augmentation pairs...")
        for i, (original, augmented) in enumerate(pairs):
            if i % 100 == 0:
                print(f"  Progress: {i}/{len(pairs)}")
            
            scores = self.compute_domain_coherence_score(original, augmented)
            
            results['semantic_similarity'].append(scores['semantic_similarity'])
            results['terminology_preservation'].append(scores['terminology_preservation'])
            results['structural_similarity'].append(scores['structural_similarity'])
            results['domain_coherence_score'].append(scores['domain_coherence_score'])
        
        # Compute summary statistics
        summary = {
            metric: {
                'mean': np.mean(values),
                'std': np.std(values),
                'median': np.median(values),
                'min': np.min(values),
                'max': np.max(values)
            }
            for metric, values in results.items()
        }
        
        return results, summary
    
    def visualize_results(self, results: Dict[str, List[float]], 
                         title: str = "Domain Coherence Analysis"):
        """
        Create comprehensive visualization of results
        
        Args:
            results: Results dictionary from evaluate_augmentation_batch
            title: Plot title
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        metrics = ['semantic_similarity', 'terminology_preservation', 
                  'structural_similarity', 'domain_coherence_score']
        labels = ['Semantic Similarity', 'Terminology Preservation',
                 'Structural Similarity', 'Domain Coherence Score']
        
        for idx, (metric, label) in enumerate(zip(metrics, labels)):
            ax = axes[idx // 2, idx % 2]
            data = results[metric]
            
            # Histogram
            ax.hist(data, bins=30, alpha=0.7, color=sns.color_palette()[idx], 
                   edgecolor='black')
            
            # Add mean line
            mean_val = np.mean(data)
            ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, 
                      label=f'Mean: {mean_val:.3f}')
            
            ax.set_xlabel('Score', fontsize=11)
            ax.set_ylabel('Frequency', fontsize=11)
            ax.set_title(label, fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(alpha=0.3)
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        return fig
    
    def compare_methods(self, 
                       base_cda_pairs: List[Tuple[str, str]],
                       gc_cda_pairs: List[Tuple[str, str]]) -> plt.Figure:
        """
        Compare Base CDA vs GC-CDA on domain coherence
        
        This is the key experiment: does GC-CDA preserve domain meaning better?
        
        Args:
            base_cda_pairs: List of (original, base_cda_augmented) pairs
            gc_cda_pairs: List of (original, gc_cda_augmented) pairs
            
        Returns:
            Comparison figure
        """
        print("Evaluating Base CDA...")
        base_results, base_summary = self.evaluate_augmentation_batch(base_cda_pairs)
        
        print("Evaluating GC-CDA...")
        gc_results, gc_summary = self.evaluate_augmentation_batch(gc_cda_pairs)
        
        # Create comparison plot
        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        
        metrics = ['semantic_similarity', 'terminology_preservation',
                  'structural_similarity', 'domain_coherence_score']
        labels = ['Semantic\nSimilarity', 'Terminology\nPreservation',
                 'Structural\nSimilarity', 'Domain\nCoherence']
        
        for idx, (metric, label) in enumerate(zip(metrics, labels)):
            ax = axes[idx]
            
            base_mean = base_summary[metric]['mean']
            gc_mean = gc_summary[metric]['mean']
            
            base_std = base_summary[metric]['std']
            gc_std = gc_summary[metric]['std']
            
            x = np.arange(2)
            bars = ax.bar(x, [base_mean, gc_mean], 
                         yerr=[base_std, gc_std],
                         color=['#ff7f0e', '#2ca02c'],
                         alpha=0.8, capsize=5)
            
            # Add value labels
            for i, (bar, val) in enumerate(zip(bars, [base_mean, gc_mean])):
                ax.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                       f'{val:.3f}', ha='center', fontweight='bold')
            
            ax.set_xticks(x)
            ax.set_xticklabels(['Base CDA', 'GC-CDA'])
            ax.set_ylabel('Score', fontsize=11)
            ax.set_title(label, fontsize=12, fontweight='bold')
            ax.set_ylim(0, 1.1)
            ax.grid(axis='y', alpha=0.3)
        
        plt.suptitle('Base CDA vs GC-CDA: Domain Coherence Comparison', 
                    fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        # Print statistical comparison
        print("\n=== STATISTICAL COMPARISON ===")
        for metric in metrics:
            base_mean = base_summary[metric]['mean']
            gc_mean = gc_summary[metric]['mean']
            improvement = ((gc_mean - base_mean) / base_mean) * 100
            
            print(f"\n{metric}:")
            print(f"  Base CDA: {base_mean:.4f} ± {base_summary[metric]['std']:.4f}")
            print(f"  GC-CDA:   {gc_mean:.4f} ± {gc_summary[metric]['std']:.4f}")
            print(f"  Improvement: {improvement:+.2f}%")
        
        return fig


# Example usage
if __name__ == "__main__":
    # Initialize evaluator
    evaluator = DomainCoherenceEvaluator()
    
    # Example pairs (in real usage, load from CDA outputs)
    test_pairs = [
        ("The male researcher developed a novel algorithm for natural language processing.",
         "The female researcher developed a novel algorithm for natural language processing."),
        
        ("His neural network architecture achieved state-of-the-art results.",
         "Her neural network architecture achieved state-of-the-art results."),
    ]
    
    # Evaluate single pair
    original, augmented = test_pairs[0]
    scores = evaluator.compute_domain_coherence_score(original, augmented)
    
    print("=== DOMAIN COHERENCE EVALUATION ===")
    print(f"Original:  {original}")
    print(f"Augmented: {augmented}")
    print(f"\nScores:")
    for metric, value in scores.items():
        if metric != 'components_weighted':
            print(f"  {metric}: {value:.4f}")
    
    print(f"\n✅ Domain coherence preserved: {'Yes' if scores['domain_coherence_score'] > 0.8 else 'Partially' if scores['domain_coherence_score'] > 0.6 else 'No'}")
