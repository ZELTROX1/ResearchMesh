"""
Core data models for the Literature Review Generator.

This module defines the fundamental data structures used throughout the system,
including research papers, processed documents, analysis results, and literature reviews.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional, Union
from enum import Enum

import numpy as np
from pydantic import BaseModel, Field, field_validator


class StudyType(str, Enum):
    """Types of research methodologies."""
    EXPERIMENTAL = "experimental"
    OBSERVATIONAL = "observational"
    COMPUTATIONAL = "computational"
    THEORETICAL = "theoretical"


class GapType(str, Enum):
    """Types of research gaps."""
    METHODOLOGICAL = "methodological"
    THEMATIC = "thematic"
    EMPIRICAL = "empirical"


class ErrorCategory(str, Enum):
    """Categories for structured error reporting."""
    INPUT = "input"
    PROCESSING = "processing"
    SYSTEM = "system"
    EXTERNAL = "external"


class CitationStyle(str, Enum):
    """Supported citation formats."""
    APA = "apa"
    MLA = "mla"
    CHICAGO = "chicago"


@dataclass
class ResearchPaper:
    """A single research paper with metadata and abstract."""
    id: str
    title: str
    authors: List[str]
    year: int
    abstract: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    doi: Optional[str] = None
    journal: Optional[str] = None
    
    def __post_init__(self):
        """Validate paper data after initialization."""
        if not self.title.strip():
            raise ValueError("Paper title cannot be empty")
        if not self.authors:
            raise ValueError("Paper must have at least one author")
        if self.year < 1900 or self.year > datetime.now().year:
            raise ValueError(f"Invalid publication year: {self.year}")
        if not self.abstract.strip():
            raise ValueError("Paper abstract cannot be empty")


@dataclass
class Token:
    """A single token with linguistic annotations."""
    text: str
    lemma: str
    pos: str
    tag: str
    dep: str
    is_alpha: bool
    is_stop: bool
    is_punct: bool


@dataclass
class NamedEntity:
    """A named entity with type and span information."""
    text: str
    label: str
    start: int
    end: int
    confidence: float = 1.0


@dataclass
class Sentence:
    """A sentence with tokens and linguistic features."""
    text: str
    tokens: List[Token]
    entities: List[NamedEntity]
    start: int
    end: int


@dataclass
class DependencyTree:
    """Dependency parse tree representation."""
    root: Token
    relations: List[tuple[Token, str, Token]]  # (head, relation, dependent)


@dataclass
class ProcessedDocument:
    """A document processed through the NLP pipeline."""
    paper_id: str
    tokens: List[Token]
    sentences: List[Sentence]
    entities: List[NamedEntity]
    dependency_tree: DependencyTree
    original_text: str
    processing_time: float = 0.0
    
    @property
    def word_count(self) -> int:
        """Count of non-punctuation tokens."""
        return sum(1 for token in self.tokens if token.is_alpha)


@dataclass
class Embedding:
    """Vector embedding representation."""
    vector: np.ndarray
    model_name: str
    dimension: int
    
    def __post_init__(self):
        """Validate embedding dimensions."""
        if self.vector.shape[0] != self.dimension:
            raise ValueError(f"Vector dimension {self.vector.shape[0]} != {self.dimension}")


@dataclass
class Keyword:
    """A keyword with relevance score."""
    term: str
    score: float
    frequency: int
    document_frequency: int


@dataclass
class DocumentCluster:
    """A cluster of similar documents."""
    id: str
    paper_ids: List[str]
    centroid: Optional[np.ndarray] = None
    similarity_threshold: float = 0.7
    cluster_type: str = "statistical"  # statistical, semantic


@dataclass
class SemanticCluster:
    """A semantic cluster with embedding-based similarity."""
    id: str
    paper_ids: List[str]
    centroid_embedding: Embedding
    coherence_score: float
    representative_terms: List[str] = field(default_factory=list)


@dataclass
class Topic:
    """A discovered topic with associated papers and terms."""
    id: str
    label: str
    keywords: List[str]
    coherence_score: float
    representative_papers: List[str]
    probability_distribution: Optional[Dict[str, float]] = None
    
    def __post_init__(self):
        """Validate topic data."""
        if not self.keywords:
            raise ValueError("Topic must have at least one keyword")
        if not (0.0 <= self.coherence_score <= 1.0):
            raise ValueError(f"Coherence score must be between 0 and 1: {self.coherence_score}")


@dataclass
class TopicAssignment:
    """Assignment of a document to topics with confidence scores."""
    paper_id: str
    topic_assignments: Dict[str, float]  # topic_id -> confidence
    primary_topic: str
    
    def __post_init__(self):
        """Validate topic assignments."""
        if not self.topic_assignments:
            raise ValueError("Must have at least one topic assignment")
        if self.primary_topic not in self.topic_assignments:
            raise ValueError("Primary topic must be in topic assignments")


@dataclass
class Methodology:
    """Research methodology description."""
    study_type: StudyType
    sample_size: Optional[int] = None
    analytical_approach: str = ""
    key_components: List[str] = field(default_factory=list)
    similarity_score: float = 0.0
    
    def __post_init__(self):
        """Validate methodology data."""
        if self.sample_size is not None and self.sample_size < 0:
            raise ValueError("Sample size cannot be negative")


@dataclass
class ResearchGap:
    """An identified research gap."""
    gap_type: GapType
    description: str
    supporting_evidence: List[str]
    affected_papers: List[str]
    severity: float
    
    def __post_init__(self):
        """Validate research gap data."""
        if not (0.0 <= self.severity <= 1.0):
            raise ValueError(f"Severity must be between 0 and 1: {self.severity}")
        if not self.description.strip():
            raise ValueError("Gap description cannot be empty")


@dataclass
class Citation:
    """A bibliographic citation."""
    paper_id: str
    citation_key: str
    formatted_citation: str
    style: CitationStyle
    authors: List[str]
    year: int
    title: str


@dataclass
class ThematicSection:
    """A thematic section of the literature review."""
    title: str
    content: str
    topic_ids: List[str]
    cited_papers: List[str]
    word_count: int = 0
    
    def __post_init__(self):
        """Calculate word count if not provided."""
        if self.word_count == 0:
            self.word_count = len(self.content.split())


@dataclass
class ReviewMetadata:
    """Metadata for a literature review."""
    generation_time: datetime
    corpus_size: int
    processing_time: float
    model_versions: Dict[str, str]
    quality_metrics: Dict[str, float] = field(default_factory=dict)


@dataclass
class LiteratureReview:
    """A complete literature review with all sections."""
    introduction: str
    thematic_sections: List[ThematicSection]
    methodology_comparison: str
    research_gaps: str
    conclusion: str
    bibliography: List[Citation]
    metadata: ReviewMetadata
    
    @property
    def total_word_count(self) -> int:
        """Total word count of the review."""
        intro_words = len(self.introduction.split())
        section_words = sum(section.word_count for section in self.thematic_sections)
        method_words = len(self.methodology_comparison.split())
        gaps_words = len(self.research_gaps.split())
        conclusion_words = len(self.conclusion.split())
        return intro_words + section_words + method_words + gaps_words + conclusion_words
    
    @property
    def citation_coverage(self) -> float:
        """Percentage of papers cited in the review."""
        if self.metadata.corpus_size == 0:
            return 0.0
        return len(self.bibliography) / self.metadata.corpus_size


# Analysis result containers
@dataclass
class StatisticalResults:
    """Results from statistical analysis."""
    tfidf_matrix: Any  # scipy sparse matrix
    similarity_matrix: np.ndarray
    keywords: List[Keyword]
    document_clusters: List[DocumentCluster]


@dataclass
class SemanticResults:
    """Results from semantic analysis."""
    embeddings: List[Embedding]
    semantic_clusters: List[SemanticCluster]
    semantic_similarity: np.ndarray


@dataclass
class TopicResults:
    """Results from topic modeling."""
    lda_topics: List[Topic]
    bert_topics: List[Topic]
    topic_assignments: List[TopicAssignment]
    coherence_scores: Dict[str, float]


@dataclass
class MethodologyResults:
    """Results from methodology analysis."""
    methodologies: Dict[str, Methodology]  # paper_id -> methodology
    similarity_matrix: np.ndarray
    conflicts: List[tuple[str, str, str]]  # (paper1_id, paper2_id, conflict_description)


@dataclass
class GapResults:
    """Results from gap detection."""
    detected_gaps: List[ResearchGap]
    coverage_analysis: Dict[str, float]
    underexplored_themes: List[str]


@dataclass
class AnalysisResults:
    """Complete analysis results from all pipeline stages."""
    statistical_analysis: StatisticalResults
    semantic_analysis: SemanticResults
    topic_analysis: TopicResults
    methodology_analysis: MethodologyResults
    gap_analysis: GapResults


# API Models using Pydantic for validation
class ResearchPaperInput(BaseModel):
    """Input model for research paper submission."""
    title: str = Field(..., min_length=1, max_length=500)
    authors: List[str] = Field(..., min_length=1, max_length=20)
    year: int = Field(..., ge=1900, le=datetime.now().year)
    abstract: str = Field(..., min_length=1, max_length=5000)
    doi: Optional[str] = None
    journal: Optional[str] = None
    
    @field_validator('authors')
    @classmethod
    def validate_authors(cls, v):
        """Validate author names are not empty."""
        for author in v:
            if not author.strip():
                raise ValueError("Author names cannot be empty")
        return v


class ProcessingConfig(BaseModel):
    """Configuration for processing pipeline."""
    max_topics: int = Field(default=10, ge=3, le=20)
    similarity_threshold: float = Field(default=0.7, ge=0.0, le=1.0)
    min_cluster_size: int = Field(default=2, ge=1)
    citation_style: CitationStyle = CitationStyle.APA
    enable_gpu: bool = False
    cache_embeddings: bool = True


class CorpusRequest(BaseModel):
    """Request model for corpus submission."""
    papers: List[ResearchPaperInput] = Field(..., min_length=1, max_length=100)
    configuration: Optional[ProcessingConfig] = None
    output_format: str = Field(default="markdown", pattern="^(markdown|json)$")
    citation_style: CitationStyle = CitationStyle.APA


class ValidationError(BaseModel):
    """Validation error details."""
    field: str
    message: str
    invalid_value: Any


class ValidationResult(BaseModel):
    """Result of corpus validation."""
    is_valid: bool
    errors: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)
    paper_count: int = 0


class ProcessingStatus(BaseModel):
    """Processing status information."""
    job_id: str
    status: str  # queued, processing, completed, failed
    progress: float = Field(ge=0.0, le=1.0)
    current_stage: Optional[str] = None
    estimated_completion: Optional[datetime] = None
    error_message: Optional[str] = None
    error_code: Optional[str] = None


class QualityMetrics(BaseModel):
    """Quality assessment metrics."""
    rouge_scores: Dict[str, float] = Field(default_factory=dict)
    bert_score: float = Field(ge=0.0, le=1.0)
    citation_coverage: float = Field(ge=0.0, le=1.0)
    coherence_score: float = Field(ge=0.0, le=1.0)
    word_count: int = Field(ge=0)


class LiteratureReviewResponse(BaseModel):
    """Response model for literature review."""
    job_id: str
    status: str
    review: Optional[Dict[str, Any]] = None  # Serialized LiteratureReview
    processing_time: Optional[float] = None
    quality_metrics: Optional[QualityMetrics] = None
    created_at: datetime
    completed_at: Optional[datetime] = None


class ErrorResponse(BaseModel):
    """Structured API error response."""
    error_code: str
    category: ErrorCategory
    message: str
    stage: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)
    retryable: bool = False
    timestamp: datetime = Field(default_factory=datetime.now)
