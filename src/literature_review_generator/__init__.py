"""
Literature Review Generator

An advanced NLP system that synthesizes multiple research papers into structured,
citation-aware literature reviews through deep linguistic analysis, semantic reasoning,
and large language model integration.
"""

__version__ = "0.1.0"
__author__ = "Literature Review Generator Team"
__email__ = "team@example.com"

from .core.models import ResearchPaper, LiteratureReview
from .core.pipeline import LiteratureReviewPipeline

__all__ = [
    "ResearchPaper",
    "LiteratureReview", 
    "LiteratureReviewPipeline",
]