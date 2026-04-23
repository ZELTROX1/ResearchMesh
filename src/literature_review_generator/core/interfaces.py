"""
Interface definitions for the Literature Review Generator components.

This module defines the abstract interfaces that all components must implement,
ensuring consistent APIs and enabling dependency injection and testing.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .models import (
    AnalysisResults,
    Citation,
    DocumentCluster,
    Embedding,
    GapResults,
    Keyword,
    LiteratureReview,
    Methodology,
    MethodologyResults,
    ProcessedDocument,
    ResearchGap,
    ResearchPaper,
    SemanticCluster,
    SemanticResults,
    StatisticalResults,
    Topic,
    TopicAssignment,
    TopicResults,
)


class IPreprocessor(ABC):
    """Interface for document preprocessing components."""
    
    @abstractmethod
    def process_corpus(self, papers: List[ResearchPaper]) -> List[ProcessedDocument]:
        """Process raw abstracts through linguistic analysis pipeline.
        
        Args:
            papers: List of research papers to process.
            
        Returns:
            List of processed documents with linguistic annotations.
            
        Raises:
            PreprocessingError: If processing fails for critical reasons.
        """
        pass
    
    @abstractmethod
    def validate_language(self, text: str) -> bool:
        """Validate that text is in English.
        
        Args:
            text: Text to validate.
            
        Returns:
            True if text is in English, False otherwise.
        """
        pass
    
    @abstractmethod
    def process_single_document(self, paper: ResearchPaper) -> ProcessedDocument:
        """Process a single document.
        
        Args:
            paper: Research paper to process.
            
        Returns:
            Processed document with linguistic annotations.
        """
        pass


class IStatisticalAnalyzer(ABC):
    """Interface for statistical analysis components."""
    
    @abstractmethod
    def compute_tfidf(self, documents: List[ProcessedDocument]) -> Any:
        """Generate TF-IDF representation of corpus.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            TF-IDF matrix (scipy sparse matrix).
        """
        pass
    
    @abstractmethod
    def calculate_similarity(self, tfidf_matrix: Any) -> np.ndarray:
        """Compute pairwise cosine similarities.
        
        Args:
            tfidf_matrix: TF-IDF matrix from compute_tfidf.
            
        Returns:
            Similarity matrix with pairwise cosine similarities.
        """
        pass
    
    @abstractmethod
    def extract_keywords(self, tfidf_matrix: Any, top_k: int = 50) -> List[Keyword]:
        """Extract top keywords by TF-IDF score.
        
        Args:
            tfidf_matrix: TF-IDF matrix from compute_tfidf.
            top_k: Number of top keywords to extract.
            
        Returns:
            List of keywords ranked by TF-IDF score.
        """
        pass
    
    @abstractmethod
    def cluster_documents(self, similarity_matrix: np.ndarray, 
                         threshold: float = 0.7) -> List[DocumentCluster]:
        """Cluster documents based on similarity.
        
        Args:
            similarity_matrix: Pairwise similarity matrix.
            threshold: Similarity threshold for clustering.
            
        Returns:
            List of document clusters.
        """
        pass
    
    @abstractmethod
    def analyze(self, documents: List[ProcessedDocument]) -> StatisticalResults:
        """Perform complete statistical analysis.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            Complete statistical analysis results.
        """
        pass


class ISemanticAnalyzer(ABC):
    """Interface for semantic analysis components."""
    
    @abstractmethod
    def generate_embeddings(self, documents: List[ProcessedDocument]) -> List[Embedding]:
        """Generate transformer-based document embeddings.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            List of document embeddings.
        """
        pass
    
    @abstractmethod
    def cluster_documents(self, embeddings: List[Embedding]) -> List[SemanticCluster]:
        """Perform semantic clustering using FAISS.
        
        Args:
            embeddings: List of document embeddings.
            
        Returns:
            List of semantic clusters.
        """
        pass
    
    @abstractmethod
    def compute_semantic_similarity(self, embeddings: List[Embedding]) -> np.ndarray:
        """Calculate semantic similarity scores.
        
        Args:
            embeddings: List of document embeddings.
            
        Returns:
            Semantic similarity matrix.
        """
        pass
    
    @abstractmethod
    def analyze(self, documents: List[ProcessedDocument]) -> SemanticResults:
        """Perform complete semantic analysis.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            Complete semantic analysis results.
        """
        pass


class ITopicModeler(ABC):
    """Interface for topic modeling components."""
    
    @abstractmethod
    def discover_topics_lda(self, documents: List[ProcessedDocument]) -> List[Topic]:
        """Apply Latent Dirichlet Allocation for topic discovery.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            List of discovered topics from LDA.
        """
        pass
    
    @abstractmethod
    def discover_topics_bert(self, documents: List[ProcessedDocument], 
                           embeddings: List[Embedding]) -> List[Topic]:
        """Apply BERTopic for transformer-based topic modeling.
        
        Args:
            documents: List of processed documents.
            embeddings: Document embeddings for BERTopic.
            
        Returns:
            List of discovered topics from BERTopic.
        """
        pass
    
    @abstractmethod
    def assign_topics(self, documents: List[ProcessedDocument], 
                     topics: List[Topic]) -> List[TopicAssignment]:
        """Assign documents to discovered topics with confidence scores.
        
        Args:
            documents: List of processed documents.
            topics: List of discovered topics.
            
        Returns:
            List of topic assignments for each document.
        """
        pass
    
    @abstractmethod
    def analyze(self, documents: List[ProcessedDocument], 
               embeddings: List[Embedding]) -> TopicResults:
        """Perform complete topic modeling analysis.
        
        Args:
            documents: List of processed documents.
            embeddings: Document embeddings.
            
        Returns:
            Complete topic modeling results.
        """
        pass


class IMethodologyExtractor(ABC):
    """Interface for methodology extraction components."""
    
    @abstractmethod
    def extract_methodology(self, document: ProcessedDocument) -> Optional[Methodology]:
        """Extract methodology from a single document.
        
        Args:
            document: Processed document to analyze.
            
        Returns:
            Extracted methodology or None if not found.
        """
        pass
    
    @abstractmethod
    def compare_methodologies(self, method1: Methodology, 
                            method2: Methodology) -> float:
        """Calculate similarity between two methodologies.
        
        Args:
            method1: First methodology.
            method2: Second methodology.
            
        Returns:
            Similarity score between 0 and 1.
        """
        pass
    
    @abstractmethod
    def detect_conflicts(self, methodologies: Dict[str, Methodology]) -> List[Tuple[str, str, str]]:
        """Detect conflicting methodologies.
        
        Args:
            methodologies: Dictionary mapping paper IDs to methodologies.
            
        Returns:
            List of conflicts as (paper1_id, paper2_id, conflict_description).
        """
        pass
    
    @abstractmethod
    def analyze(self, documents: List[ProcessedDocument]) -> MethodologyResults:
        """Perform complete methodology analysis.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            Complete methodology analysis results.
        """
        pass


class IGapDetector(ABC):
    """Interface for research gap detection components."""
    
    @abstractmethod
    def detect_explicit_gaps(self, documents: List[ProcessedDocument]) -> List[ResearchGap]:
        """Detect explicitly stated limitations and gaps.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            List of explicitly stated research gaps.
        """
        pass
    
    @abstractmethod
    def infer_coverage_gaps(self, topic_results: TopicResults, 
                          methodology_results: MethodologyResults) -> List[ResearchGap]:
        """Infer gaps through coverage analysis.
        
        Args:
            topic_results: Results from topic modeling.
            methodology_results: Results from methodology analysis.
            
        Returns:
            List of inferred research gaps.
        """
        pass
    
    @abstractmethod
    def analyze(self, documents: List[ProcessedDocument], 
               topic_results: TopicResults,
               methodology_results: MethodologyResults) -> GapResults:
        """Perform complete gap detection analysis.
        
        Args:
            documents: List of processed documents.
            topic_results: Results from topic modeling.
            methodology_results: Results from methodology analysis.
            
        Returns:
            Complete gap detection results.
        """
        pass


class ISynthesisEngine(ABC):
    """Interface for literature review synthesis components."""
    
    @abstractmethod
    def generate_review(self, analysis_results: AnalysisResults, 
                       papers: List[ResearchPaper]) -> LiteratureReview:
        """Generate coherent literature review from analytical results.
        
        Args:
            analysis_results: Complete analysis results from all pipeline stages.
            papers: Original research papers.
            
        Returns:
            Generated literature review.
        """
        pass
    
    @abstractmethod
    def generate_introduction(self, analysis_results: AnalysisResults) -> str:
        """Generate introduction section.
        
        Args:
            analysis_results: Complete analysis results.
            
        Returns:
            Introduction text.
        """
        pass
    
    @abstractmethod
    def generate_thematic_sections(self, analysis_results: AnalysisResults) -> List[Any]:
        """Generate thematic sections based on topics.
        
        Args:
            analysis_results: Complete analysis results.
            
        Returns:
            List of thematic sections.
        """
        pass
    
    @abstractmethod
    def generate_conclusion(self, analysis_results: AnalysisResults) -> str:
        """Generate conclusion section.
        
        Args:
            analysis_results: Complete analysis results.
            
        Returns:
            Conclusion text.
        """
        pass


class ICitationHandler(ABC):
    """Interface for citation management components."""
    
    @abstractmethod
    def create_citation_index(self, papers: List[ResearchPaper]) -> Dict[str, Citation]:
        """Create citation index from paper metadata.
        
        Args:
            papers: List of research papers.
            
        Returns:
            Dictionary mapping paper IDs to citations.
        """
        pass
    
    @abstractmethod
    def format_citation(self, paper: ResearchPaper, style: str = "apa") -> str:
        """Format a single citation.
        
        Args:
            paper: Research paper to cite.
            style: Citation style (apa, mla, chicago).
            
        Returns:
            Formatted citation string.
        """
        pass
    
    @abstractmethod
    def inject_citations(self, text: str, cited_papers: List[str], 
                        citation_index: Dict[str, Citation]) -> str:
        """Inject inline citations into text.
        
        Args:
            text: Text to inject citations into.
            cited_papers: List of paper IDs to cite.
            citation_index: Citation index.
            
        Returns:
            Text with inline citations.
        """
        pass
    
    @abstractmethod
    def generate_bibliography(self, citations: List[Citation]) -> str:
        """Generate bibliography section.
        
        Args:
            citations: List of citations to include.
            
        Returns:
            Formatted bibliography.
        """
        pass


class IOutputRenderer(ABC):
    """Interface for output rendering components."""
    
    @abstractmethod
    def render_markdown(self, review: LiteratureReview) -> str:
        """Render literature review as Markdown.
        
        Args:
            review: Literature review to render.
            
        Returns:
            Markdown-formatted text.
        """
        pass
    
    @abstractmethod
    def render_json(self, review: LiteratureReview) -> Dict[str, Any]:
        """Render literature review as JSON.
        
        Args:
            review: Literature review to render.
            
        Returns:
            JSON-serializable dictionary.
        """
        pass
    
    @abstractmethod
    def parse_json(self, json_data: Dict[str, Any]) -> LiteratureReview:
        """Parse JSON data back to LiteratureReview object.
        
        Args:
            json_data: JSON data to parse.
            
        Returns:
            Reconstructed LiteratureReview object.
        """
        pass
    
    @abstractmethod
    def markdown_to_json(self, markdown_text: str) -> Dict[str, Any]:
        """Convert Markdown text to JSON format.
        
        Args:
            markdown_text: Markdown text to convert.
            
        Returns:
            JSON-serializable dictionary.
        """
        pass


class IQualityEvaluator(ABC):
    """Interface for quality evaluation components."""
    
    @abstractmethod
    def compute_rouge_scores(self, generated_text: str, 
                           reference_texts: List[str]) -> Dict[str, float]:
        """Compute ROUGE scores.
        
        Args:
            generated_text: Generated literature review text.
            reference_texts: Reference texts for comparison.
            
        Returns:
            Dictionary of ROUGE scores.
        """
        pass
    
    @abstractmethod
    def compute_bert_score(self, generated_text: str, 
                         reference_texts: List[str]) -> float:
        """Compute BERTScore.
        
        Args:
            generated_text: Generated literature review text.
            reference_texts: Reference texts for comparison.
            
        Returns:
            BERTScore value.
        """
        pass
    
    @abstractmethod
    def evaluate_coherence(self, review: LiteratureReview) -> float:
        """Evaluate narrative coherence.
        
        Args:
            review: Literature review to evaluate.
            
        Returns:
            Coherence score between 0 and 1.
        """
        pass
    
    @abstractmethod
    def evaluate_citation_coverage(self, review: LiteratureReview) -> float:
        """Evaluate citation coverage.
        
        Args:
            review: Literature review to evaluate.
            
        Returns:
            Citation coverage percentage.
        """
        pass


class ICacheManager(ABC):
    """Interface for caching components."""
    
    @abstractmethod
    def get(self, key: str) -> Optional[Any]:
        """Get value from cache.
        
        Args:
            key: Cache key.
            
        Returns:
            Cached value or None if not found.
        """
        pass
    
    @abstractmethod
    def set(self, key: str, value: Any, ttl: Optional[int] = None) -> None:
        """Set value in cache.
        
        Args:
            key: Cache key.
            value: Value to cache.
            ttl: Time to live in seconds.
        """
        pass
    
    @abstractmethod
    def delete(self, key: str) -> None:
        """Delete value from cache.
        
        Args:
            key: Cache key to delete.
        """
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """Clear all cached values."""
        pass


# Exception classes for interface implementations
class PreprocessingError(Exception):
    """Raised when document preprocessing fails."""
    pass


class StatisticalAnalysisError(Exception):
    """Raised when statistical analysis fails."""
    pass


class SemanticAnalysisError(Exception):
    """Raised when semantic analysis fails."""
    pass


class TopicModelingError(Exception):
    """Raised when topic modeling fails."""
    pass


class MethodologyExtractionError(Exception):
    """Raised when methodology extraction fails."""
    pass


class GapDetectionError(Exception):
    """Raised when gap detection fails."""
    pass


class SynthesisError(Exception):
    """Raised when literature review synthesis fails."""
    pass


class CitationError(Exception):
    """Raised when citation handling fails."""
    pass


class RenderingError(Exception):
    """Raised when output rendering fails."""
    pass


class QualityEvaluationError(Exception):
    """Raised when quality evaluation fails."""
    pass


class CacheError(Exception):
    """Raised when cache operations fail."""
    pass