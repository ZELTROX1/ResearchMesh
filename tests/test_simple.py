"""
Simple tests for basic functionality without complex imports.
"""

import pytest
from datetime import datetime

def test_basic_imports():
    """Test that we can import basic components."""
    from literature_review_generator.core.models import ResearchPaper, LiteratureReview, ReviewMetadata
    
    # Test creating a research paper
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

def test_citation_handler():
    """Test citation handler functionality."""
    from literature_review_generator.citation.citation_handler import CitationHandler
    from literature_review_generator.core.models import ResearchPaper
    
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
    assert "study of natural language processing" in apa_citation.lower()

def test_output_renderer():
    """Test output renderer functionality."""
    from literature_review_generator.output.output_renderer import OutputRenderer
    from literature_review_generator.core.models import LiteratureReview, ReviewMetadata
    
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
    
    # Test markdown rendering
    markdown = renderer.render_markdown(review)
    assert "# Literature Review" in markdown
    assert "## Introduction" in markdown
    assert "Test introduction content." in markdown
    
    # Test JSON rendering
    json_data = renderer.render_json(review)
    assert 'metadata' in json_data
    assert 'content' in json_data
    assert json_data['content']['introduction'] == "Test introduction content."

if __name__ == "__main__":
    pytest.main([__file__])