"""
Basic functionality tests for the Literature Review Generator.

This module contains simple tests to verify that the core components
can be imported and instantiated correctly.
"""

import pytest
from datetime import datetime

from literature_review_generator.core.models import ResearchPaper, LiteratureReview, ReviewMetadata
from literature_review_generator.core.config import ConfigManager
from literature_review_generator.preprocessing.spacy_preprocessor import SpacyPreprocessor
from literature_review_generator.analysis.statistical_analyzer import StatisticalAnalyzer
from literature_review_generator.analysis.semantic_analyzer import SemanticAnalyzer
from literature_review_generator.citation.citation_handler import CitationHandler
from literature_review_generator.output.output_renderer import OutputRenderer


class TestBasicFunctionality:
    """Test basic functionality of core components."""
    
    def test_research_paper_creation(self):
        """Test creating a valid research paper."""
        paper = ResearchPaper(
            id="test_paper_1",
            title="Test Paper on Machine Learning",
            authors=["Smith, J.", "Johnson, A."],
            year=2023,
            abstract="This is a test abstract that is long enough to meet the minimum requirements for processing. It contains sufficient content to test the preprocessing pipeline and other components of the literature review generator system."
        )
        
        assert paper.id == "test_paper_1"
        assert paper.title == "Test Paper on Machine Learning"
        assert len(paper.authors) == 2
        assert paper.year == 2023
        assert len(paper.abstract) >= 50
    
    def test_research_paper_validation(self):
        """Test research paper validation."""
        # Short abstracts are allowed and handled later with warnings
        paper = ResearchPaper(
            id="test_paper_2",
            title="Test Paper",
            authors=["Smith, J."],
            year=2023,
            abstract="Too short"
        )
        assert paper.abstract == "Too short"
        
        # Test empty authors (should raise ValueError)
        with pytest.raises(ValueError, match="must have at least one author"):
            ResearchPaper(
                id="test_paper_3",
                title="Test Paper",
                authors=[],
                year=2023,
                abstract="This is a sufficiently long abstract for testing purposes and validation."
            )

        with pytest.raises(ValueError, match="abstract cannot be empty"):
            ResearchPaper(
                id="test_paper_4",
                title="Test Paper",
                authors=["Smith, J."],
                year=2023,
                abstract="   "
            )
    
    def test_config_manager_initialization(self):
        """Test configuration manager initialization."""
        config_manager = ConfigManager()
        assert config_manager is not None
        
        # Test that we can get a config (will use defaults if no file found)
        config = config_manager.get_config()
        assert config is not None
        assert hasattr(config, 'models')
        assert hasattr(config, 'llm')
    
    def test_statistical_analyzer_initialization(self):
        """Test statistical analyzer initialization."""
        analyzer = StatisticalAnalyzer()
        assert analyzer is not None
        assert analyzer.vectorizer is not None
        
        # Test vectorizer info
        info = analyzer.get_vectorizer_info()
        assert 'vocabulary_size' in info
        assert 'normalization' in info
    
    def test_citation_handler_initialization(self):
        """Test citation handler initialization."""
        handler = CitationHandler()
        assert handler is not None
        assert handler.default_style is not None
    
    def test_citation_formatting(self):
        """Test basic citation formatting."""
        handler = CitationHandler()
        
        paper = ResearchPaper(
            id="test_paper_4",
            title="A Study of Natural Language Processing",
            authors=["Smith, John", "Doe, Jane"],
            year=2023,
            abstract="This is a comprehensive study of natural language processing techniques and their applications in modern research."
        )
        
        # Test APA formatting
        apa_citation = handler.format_citation(paper, "apa")
        assert "Smith, J." in apa_citation
        assert "(2023)" in apa_citation
        assert "a study of natural language processing" in apa_citation.lower()
        
        # Test MLA formatting
        mla_citation = handler.format_citation(paper, "mla")
        assert "Smith, John" in mla_citation
        assert "2023" in mla_citation
    
    def test_output_renderer_initialization(self):
        """Test output renderer initialization."""
        renderer = OutputRenderer()
        assert renderer is not None
        
        # Test format info
        info = renderer.get_format_info()
        assert 'supported_formats' in info
        assert 'markdown' in info['supported_formats']
        assert 'json' in info['supported_formats']
    
    def test_literature_review_creation(self):
        """Test creating a literature review object."""
        metadata = ReviewMetadata(
            generation_time=datetime.now(),
            corpus_size=5,
            processing_time=10.5,
            model_versions={"test": "1.0"}
        )
        
        review = LiteratureReview(
            introduction="This is a test introduction.",
            thematic_sections=[],
            methodology_comparison="This is a test methodology comparison.",
            research_gaps="These are test research gaps.",
            conclusion="This is a test conclusion.",
            bibliography=[],
            metadata=metadata
        )
        
        assert review.introduction == "This is a test introduction."
        assert review.total_word_count > 0
        assert review.citation_coverage == 0.0  # No citations
        assert review.metadata.corpus_size == 5
    
    def test_basic_markdown_rendering(self):
        """Test basic markdown rendering."""
        renderer = OutputRenderer()
        
        metadata = ReviewMetadata(
            generation_time=datetime.now(),
            corpus_size=3,
            processing_time=5.0,
            model_versions={"test": "1.0"}
        )
        
        review = LiteratureReview(
            introduction="Test introduction content.",
            thematic_sections=[],
            methodology_comparison="Test methodology content.",
            research_gaps="Test gaps content.",
            conclusion="Test conclusion content.",
            bibliography=[],
            metadata=metadata
        )
        
        markdown = renderer.render_markdown(review)
        
        assert "# Literature Review" in markdown
        assert "## Introduction" in markdown
        assert "Test introduction content." in markdown
        assert "## Conclusion" in markdown
        assert "Test conclusion content." in markdown
    
    def test_basic_json_rendering(self):
        """Test basic JSON rendering."""
        renderer = OutputRenderer()
        
        metadata = ReviewMetadata(
            generation_time=datetime.now(),
            corpus_size=3,
            processing_time=5.0,
            model_versions={"test": "1.0"}
        )
        
        review = LiteratureReview(
            introduction="Test introduction content.",
            thematic_sections=[],
            methodology_comparison="Test methodology content.",
            research_gaps="Test gaps content.",
            conclusion="Test conclusion content.",
            bibliography=[],
            metadata=metadata
        )
        
        json_data = renderer.render_json(review)
        
        assert 'metadata' in json_data
        assert 'content' in json_data
        assert json_data['content']['introduction'] == "Test introduction content."
        assert json_data['metadata']['corpus_size'] == 3
        assert json_data['format_version'] == "1.0"


if __name__ == "__main__":
    pytest.main([__file__])
