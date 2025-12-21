"""
arXiv Data Collection and Preprocessing
Collects CS papers and preprocesses for bias detection pipeline
"""

import arxiv
import re
from typing import List, Dict
import json
from pathlib import Path
import spacy
from tqdm import tqdm

class ArxivDataCollector:
    """Collect and preprocess arXiv papers for bias analysis"""
    
    def __init__(self, output_dir: str = "data/arxiv_processed"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.nlp = spacy.load("en_core_web_sm")
        
    def collect_papers(self, 
                      categories: List[str] = ["cs.AI", "cs.CL", "cs.LG"],
                      max_results: int = 10000,
                      start_year: int = 2020) -> List[Dict]:
        """
        Collect papers from arXiv API
        
        Args:
            categories: arXiv categories to search
            max_results: Maximum number of papers to collect
            start_year: Only papers from this year onwards
            
        Returns:
            List of paper dictionaries with metadata
        """
        query = " OR ".join([f"cat:{cat}" for cat in categories])
        
        client = arxiv.Client()
        search = arxiv.Search(
            query=query,
            max_results=max_results,
            sort_by=arxiv.SortCriterion.SubmittedDate
        )
        
        papers = []
        print(f"Collecting papers from arXiv categories: {categories}")
        
        for result in tqdm(client.results(search), total=max_results, desc="Downloading"):
            # Filter by year
            if result.published.year < start_year:
                continue
                
            paper_data = {
                'arxiv_id': result.entry_id.split('/')[-1],
                'title': result.title,
                'abstract': result.summary,
                'authors': [author.name for author in result.authors],
                'published': result.published.isoformat(),
                'categories': result.categories,
                'pdf_url': result.pdf_url
            }
            papers.append(paper_data)
            
        print(f"Collected {len(papers)} papers")
        return papers
    
    def preprocess_text(self, text: str) -> str:
        """
        Clean and normalize text
        
        Args:
            text: Raw text from abstract
            
        Returns:
            Cleaned text
        """
        # Remove LaTeX commands
        text = re.sub(r'\$[^$]*\$', '', text)  # Inline math
        text = re.sub(r'\\[a-zA-Z]+\{[^}]*\}', '', text)  # Commands
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Remove newlines
        text = text.replace('\n', ' ')
        
        return text
    
    def sentence_tokenize(self, text: str) -> List[Dict]:
        """
        Split text into sentences with metadata
        
        Args:
            text: Preprocessed text
            
        Returns:
            List of sentence dictionaries
        """
        doc = self.nlp(text)
        sentences = []
        
        for i, sent in enumerate(doc.sents):
            sent_text = sent.text.strip()
            if len(sent_text.split()) >= 5:  # Filter very short sentences
                sentences.append({
                    'sent_id': i,
                    'sent_text': sent_text,
                    'length': len(sent_text.split())
                })
        
        return sentences
    
    def create_dataset(self, papers: List[Dict]) -> Dict:
        """
        Convert papers to dataset format matching Small Heap structure
        
        Args:
            papers: List of paper dictionaries
            
        Returns:
            Dataset dictionary with documents
        """
        documents = []
        total_sentences = 0
        total_tokens = 0
        
        print("Processing papers into dataset format...")
        for paper in tqdm(papers, desc="Processing"):
            # Preprocess abstract
            clean_abstract = self.preprocess_text(paper['abstract'])
            
            # Sentence tokenization
            sentences = self.sentence_tokenize(clean_abstract)
            
            if not sentences:
                continue
            
            # Create document
            doc = {
                'doc_id': paper['arxiv_id'],
                'sentences': sentences,
                'metadata': {
                    'title': paper['title'],
                    'authors': paper['authors'],
                    'published': paper['published'],
                    'categories': paper['categories']
                }
            }
            
            documents.append(doc)
            total_sentences += len(sentences)
            total_tokens += sum(s['length'] for s in sentences)
        
        dataset = {
            'name': 'ArxivCS',
            'num_documents': len(documents),
            'num_sentences': total_sentences,
            'num_tokens': total_tokens,
            'documents': documents,
            'statistics': {
                'avg_sentences_per_doc': total_sentences / len(documents) if documents else 0,
                'avg_tokens_per_sentence': total_tokens / total_sentences if total_sentences else 0
            }
        }
        
        print(f"\nDataset Statistics:")
        print(f"  Documents: {dataset['num_documents']}")
        print(f"  Sentences: {dataset['num_sentences']}")
        print(f"  Tokens: {dataset['num_tokens']:,}")
        print(f"  Avg sentences/doc: {dataset['statistics']['avg_sentences_per_doc']:.1f}")
        print(f"  Avg tokens/sentence: {dataset['statistics']['avg_tokens_per_sentence']:.1f}")
        
        return dataset
    
    def save_dataset(self, dataset: Dict, filename: str = "arxiv_dataset.json"):
        """Save dataset to JSON file"""
        filepath = self.output_dir / filename
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(dataset, f, indent=2, ensure_ascii=False)
        print(f"\nDataset saved to {filepath}")
        
    def load_dataset(self, filename: str = "arxiv_dataset.json") -> Dict:
        """Load dataset from JSON file"""
        filepath = self.output_dir / filename
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)


# Example usage
if __name__ == "__main__":
    # Initialize collector
    collector = ArxivDataCollector()
    
    # Collect papers
    papers = collector.collect_papers(
        categories=["cs.AI", "cs.CL", "cs.LG"],
        max_results=10000,
        start_year=2020
    )
    
    # Create and save dataset
    dataset = collector.create_dataset(papers)
    collector.save_dataset(dataset, "arxiv_cs_dataset.json")
    
    print("\n✅ Data collection complete!")