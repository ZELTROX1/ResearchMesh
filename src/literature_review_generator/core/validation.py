"""
Validation utilities for the Literature Review Generator.

This module provides validation functions for corpus size limits, paper validation,
and other input validation requirements.
"""

import logging
from datetime import datetime
from typing import List, Tuple

from .config import get_config
from .models import ResearchPaper, ValidationResult


logger = logging.getLogger(__name__)


class CorpusValidator:
    """Validator for research paper corpora."""

    MINIMUM_REVIEW_CORPUS_SIZE = 3
    
    def __init__(self):
        """Initialize the corpus validator."""
        self.config = get_config()
    
    def validate_corpus(self, papers: List[ResearchPaper]) -> ValidationResult:
        """Validate a corpus of research papers.
        
        Args:
            papers: List of research papers to validate.
            
        Returns:
            Validation result with errors and warnings.
        """
        errors = []
        warnings = []
        
        # Check corpus size limits
        if not papers:
            errors.append("Corpus cannot be empty")
            return ValidationResult(
                is_valid=False,
                errors=errors,
                warnings=warnings,
                paper_count=0
            )
        
        if len(papers) > self.config.api.max_corpus_size:
            errors.append(
                f"Corpus size {len(papers)} exceeds maximum {self.config.api.max_corpus_size}"
            )
        elif len(papers) < self.MINIMUM_REVIEW_CORPUS_SIZE:
            errors.append(
                f"Corpus must contain at least {self.MINIMUM_REVIEW_CORPUS_SIZE} papers for literature review generation"
            )
        
        # Validate individual papers
        for i, paper in enumerate(papers):
            paper_errors, paper_warnings = self._validate_single_paper(paper, i)
            errors.extend(paper_errors)
            warnings.extend(paper_warnings)
        
        # Check for duplicate papers
        duplicate_warnings = self._check_duplicates(papers)
        warnings.extend(duplicate_warnings)
        
        is_valid = len(errors) == 0
        
        logger.info(f"Corpus validation: {len(papers)} papers, "
                   f"{len(errors)} errors, {len(warnings)} warnings")
        
        return ValidationResult(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            paper_count=len(papers)
        )
    
    def _validate_single_paper(self, paper: ResearchPaper, index: int) -> Tuple[List[str], List[str]]:
        """Validate a single research paper.
        
        Args:
            paper: Research paper to validate.
            index: Paper index in the corpus.
            
        Returns:
            Tuple of (errors, warnings) for this paper.
        """
        errors = []
        warnings = []
        
        try:
            # Basic validation (handled by ResearchPaper.__post_init__)
            # This will raise ValueError if validation fails
            pass
        except ValueError as e:
            errors.append(f"Paper {index + 1} ({paper.id}): {e}")
            return errors, warnings
        
        # Additional validation checks
        
        # Check abstract length
        abstract_word_count = len(paper.abstract.split())
        if abstract_word_count < 50:
            warnings.append(
                f"Paper {index + 1} ({paper.id}): Abstract is short ({abstract_word_count} words)"
            )
        elif len(paper.abstract.strip()) > 5000:
            warnings.append(
                f"Paper {index + 1} ({paper.id}): Abstract is very long ({len(paper.abstract.strip())} characters)"
            )
        
        # Check title length
        title_length = len(paper.title.strip())
        if title_length < 10:
            warnings.append(
                f"Paper {index + 1} ({paper.id}): Title is short ({title_length} characters)"
            )
        elif title_length > 500:
            warnings.append(
                f"Paper {index + 1} ({paper.id}): Title is very long ({title_length} characters)"
            )
        
        # Check author count
        if len(paper.authors) > 20:
            warnings.append(
                f"Paper {index + 1} ({paper.id}): Many authors ({len(paper.authors)})"
            )
        
        # Check for empty author names
        empty_authors = [i for i, author in enumerate(paper.authors) if not author.strip()]
        if empty_authors:
            errors.append(
                f"Paper {index + 1} ({paper.id}): Empty author names at positions {empty_authors}"
            )
        
        # Check publication year
        current_year = datetime.now().year
        if paper.year > current_year:
            warnings.append(
                f"Paper {index + 1} ({paper.id}): Future publication year ({paper.year})"
            )
        elif paper.year < 1950:
            warnings.append(
                f"Paper {index + 1} ({paper.id}): Very old publication year ({paper.year})"
            )
        
        return errors, warnings
    
    def _check_duplicates(self, papers: List[ResearchPaper]) -> List[str]:
        """Check for duplicate papers in the corpus.
        
        Args:
            papers: List of research papers.
            
        Returns:
            List of warnings about duplicates.
        """
        warnings = []
        
        # Check for duplicate IDs
        ids_seen = set()
        for i, paper in enumerate(papers):
            if paper.id in ids_seen:
                warnings.append(f"Duplicate paper ID '{paper.id}' at position {i + 1}")
            ids_seen.add(paper.id)
        
        # Check for duplicate titles (case-insensitive)
        titles_seen = {}
        for i, paper in enumerate(papers):
            title_lower = paper.title.lower().strip()
            if title_lower in titles_seen:
                warnings.append(
                    f"Possible duplicate title at positions {titles_seen[title_lower] + 1} and {i + 1}: "
                    f"'{paper.title}'"
                )
            else:
                titles_seen[title_lower] = i
        
        # Check for very similar abstracts (simple heuristic)
        for i in range(len(papers)):
            for j in range(i + 1, len(papers)):
                similarity = self._calculate_simple_similarity(
                    papers[i].abstract, papers[j].abstract
                )
                if similarity > 0.9:  # Very high similarity threshold
                    warnings.append(
                        f"Very similar abstracts between papers {i + 1} and {j + 1} "
                        f"(similarity: {similarity:.2f})"
                    )
        
        return warnings
    
    def _calculate_simple_similarity(self, text1: str, text2: str) -> float:
        """Calculate simple similarity between two texts.
        
        Args:
            text1: First text.
            text2: Second text.
            
        Returns:
            Similarity score between 0 and 1.
        """
        # Simple word-based Jaccard similarity
        words1 = set(text1.lower().split())
        words2 = set(text2.lower().split())
        
        if not words1 and not words2:
            return 1.0
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1.intersection(words2))
        union = len(words1.union(words2))
        
        return intersection / union if union > 0 else 0.0
    
    def validate_corpus_size_limits(self, paper_count: int) -> Tuple[bool, List[str]]:
        """Validate corpus size against configured limits.
        
        Args:
            paper_count: Number of papers in the corpus.
            
        Returns:
            Tuple of (is_valid, error_messages).
        """
        errors = []
        
        if paper_count < self.MINIMUM_REVIEW_CORPUS_SIZE:
            errors.append(
                f"Corpus must contain at least {self.MINIMUM_REVIEW_CORPUS_SIZE} papers"
            )
        elif paper_count > self.config.api.max_corpus_size:
            errors.append(
                f"Corpus size {paper_count} exceeds maximum {self.config.api.max_corpus_size}"
            )
        
        return len(errors) == 0, errors
    
    def estimate_processing_requirements(self, papers: List[ResearchPaper]) -> dict:
        """Estimate processing requirements for a corpus.
        
        Args:
            papers: List of research papers.
            
        Returns:
            Dictionary with processing estimates.
        """
        total_text_length = sum(len(paper.abstract) for paper in papers)
        avg_text_length = total_text_length / len(papers) if papers else 0
        
        # Estimate processing time (rough heuristic)
        base_time_per_paper = 2.0  # seconds
        text_factor = max(1.0, avg_text_length / 1000)  # Scale with text length
        estimated_time = len(papers) * base_time_per_paper * text_factor
        
        # Determine if async processing is recommended
        async_recommended = len(papers) >= self.config.api.async_threshold
        
        return {
            "paper_count": len(papers),
            "total_text_length": total_text_length,
            "average_text_length": avg_text_length,
            "estimated_processing_time": estimated_time,
            "async_processing_recommended": async_recommended,
            "memory_estimate_mb": len(papers) * 5,  # Rough estimate
        }


def validate_paper_metadata(paper: ResearchPaper) -> Tuple[bool, List[str]]:
    """Validate research paper metadata.
    
    Args:
        paper: Research paper to validate.
        
    Returns:
        Tuple of (is_valid, error_messages).
    """
    errors = []
    
    # Validate required fields
    if not paper.id or not paper.id.strip():
        errors.append("Paper ID is required")
    
    if not paper.title or not paper.title.strip():
        errors.append("Paper title is required")
    
    if not paper.authors:
        errors.append("At least one author is required")
    
    if not paper.abstract or not paper.abstract.strip():
        errors.append("Paper abstract is required")
    
    # Validate field formats
    if paper.year < 1900 or paper.year > 2030:
        errors.append(f"Invalid publication year: {paper.year}")
    
    # Validate DOI format (basic check)
    if paper.doi and not paper.doi.startswith(("10.", "doi:")):
        errors.append(f"Invalid DOI format: {paper.doi}")
    
    return len(errors) == 0, errors


def validate_english_text(text: str) -> bool:
    """Simple validation that text is likely in English.
    
    Args:
        text: Text to validate.
        
    Returns:
        True if text appears to be in English.
    """
    if not text.strip():
        return False
    
    # Check for common English words
    english_words = {
        'the', 'and', 'or', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
        'this', 'that', 'these', 'those', 'is', 'are', 'was', 'were',
        'research', 'study', 'analysis', 'method', 'results', 'conclusion',
        'paper', 'article', 'work', 'approach', 'data', 'model'
    }
    
    words = text.lower().split()
    if not words:
        return False
    
    english_count = sum(1 for word in words if word in english_words)
    english_ratio = english_count / len(words)
    
    # Also check ASCII character ratio
    ascii_chars = sum(1 for char in text if ord(char) < 128)
    ascii_ratio = ascii_chars / len(text) if text else 0
    
    # Text is likely English if it has reasonable English word ratio and high ASCII ratio
    return english_ratio > 0.05 and ascii_ratio > 0.9
