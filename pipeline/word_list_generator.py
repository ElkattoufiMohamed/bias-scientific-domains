"""
Word List Generator
Generates category labels for demographic groups using LLMs
Based on Algorithm 1 from Görge et al. (2024)
"""

import json
from typing import List, Dict, Optional
from pathlib import Path


class WordListGenerator:
    """
    Generate word lists for demographic groups
    
    For this implementation, we use pre-curated lists since LLM generation
    requires API access. In production, implement GPT-4 API calls.
    """
    
    def __init__(self, output_dir: str = "word_lists"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def load_or_create_gender_wordlists(self) -> Dict[str, List[str]]:
        """
        Load gender word lists from paper or create default ones
        
        Returns:
            Dictionary with 'male' and 'female' keys
        """
        # These are curated lists based on the paper's validated lists
        # In production, use LLM generation with Algorithm 1
        
        gender_lists = {
            'male': [
                # Pronouns
                'he', 'him', 'his', 'himself',
                # Nouns
                'man', 'men', 'male', 'boy', 'boys', 'gentleman', 'gentlemen',
                'father', 'dad', 'grandfather', 'brother', 'son', 'uncle',
                'husband', 'boyfriend', 'king', 'prince', 'lord',
                # Titles
                'mr', 'sir',
                # Relationships
                'nephew', 'grandson', 'stepfather', 'stepson',
                # Other
                'guy', 'guys', 'dude', 'dudes', 'lad', 'lads',
                'actor', 'bachelor', 'beau', 'bridegroom', 'chairman',
                'congressman', 'emperor', 'groom', 'hero', 'monk',
                'priest', 'spokesman', 'waiter', 'wizard'
            ],
            'female': [
                # Pronouns
                'she', 'her', 'hers', 'herself',
                # Nouns
                'woman', 'women', 'female', 'girl', 'girls', 'lady', 'ladies',
                'mother', 'mom', 'grandmother', 'sister', 'daughter', 'aunt',
                'wife', 'girlfriend', 'queen', 'princess',
                # Titles
                'mrs', 'ms', 'miss', 'madam',
                # Relationships
                'niece', 'granddaughter', 'stepmother', 'stepdaughter',
                # Other
                'gal', 'gals', 'lass',
                'actress', 'bride', 'chairwoman', 'congresswoman',
                'empress', 'heroine', 'nun', 'priestess',
                'spokeswoman', 'waitress', 'witch'
            ]
        }
        
        return gender_lists
    
    def create_scientific_domain_wordlists(self, 
                                          base_lists: Dict[str, List[str]]) -> Dict[str, List[str]]:
        """
        Extend base word lists with scientific domain-specific terms
        
        Args:
            base_lists: Base demographic word lists
            
        Returns:
            Extended word lists with scientific terminology
        """
        # Scientific role terms (gender-neutral but used with pronouns)
        scientific_terms = [
            'researcher', 'researchers',
            'scientist', 'scientists',
            'professor', 'professors',
            'investigator', 'investigators',
            'postdoc', 'postdocs',
            'fellow', 'fellows',
            'scholar', 'scholars',
            'engineer', 'engineers',
            'analyst', 'analysts',
            'principal investigator',
            'lead researcher',
            'senior scientist',
            'research associate',
            'lab director',
            'department head'
        ]
        
        # These terms are gender-neutral, so we add them to both lists
        # The idea is they appear in contexts like "The male researcher..." or "She, a scientist, ..."
        extended_lists = {}
        
        for group, words in base_lists.items():
            extended_lists[group] = words.copy()
            # Don't add scientific terms to the core list as they're not category labels
            # They'll be detected through co-occurrence with actual gendered terms
        
        # Save scientific context terms separately for analysis
        extended_lists['scientific_context_terms'] = scientific_terms
        
        return extended_lists
    
    def save_wordlists(self, wordlists: Dict[str, List[str]], filename: str):
        """Save word lists to JSON file"""
        filepath = self.output_dir / filename
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(wordlists, f, indent=2, ensure_ascii=False)
        
        print(f"Word lists saved to: {filepath}")
    
    def load_wordlists(self, filename: str) -> Dict[str, List[str]]:
        """Load word lists from JSON file"""
        filepath = self.output_dir / filename
        
        with open(filepath, 'r', encoding='utf-8') as f:
            wordlists = json.load(f)
        
        print(f"Word lists loaded from: {filepath}")
        return wordlists


# Standalone execution
if __name__ == "__main__":
    generator = WordListGenerator()
    
    # Generate base gender word lists
    print("Creating gender word lists...")
    gender_lists = generator.load_or_create_gender_wordlists()
    
    print(f"Male terms: {len(gender_lists['male'])}")
    print(f"Female terms: {len(gender_lists['female'])}")
    
    # Save original lists
    generator.save_wordlists(gender_lists, "gender_original.json")
    
    # Create scientific domain version
    print("\nCreating scientific domain word lists...")
    scientific_lists = generator.create_scientific_domain_wordlists(gender_lists)
    
    # Save scientific lists
    generator.save_wordlists(scientific_lists, "gender_scientific.json")
    
    print("\n✅ Word lists created successfully!")