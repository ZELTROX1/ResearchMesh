"""
Tests for topic modeling functionality.

This module tests the topic modeling implementation including LDA and BERTopic
approaches, topic assignment, and integration with the analysis pipeline.
"""

import pytest
import numpy as np
from unittest.mock import Mock, patch

from src.literature_review_generator.analysis.topic_modeler import TopicModeler
from src.literature_review_generator.core.models import (
    ProcessedDocument,
    Token,
    Sentence,
    NamedEntity,
    DependencyTree,
    Embedding,
    Topic,
    TopicAssignment,
)


class TestTopicModeler:
    """Test cases for the TopicModeler class."""
    
    @pytest.fixture
    def topic_modeler(self):
        """Create a TopicModeler instance for testing."""
        return TopicModeler(min_topics=2, max_topics=5, random_state=42)
    
    @pytest.fixture
    def sample_documents(self):
        """Create sample processed documents for testing."""
        documents = []
        
        # Document 1: Machine Learning
        tokens1 = [
            Token("machine", "machine", "NOUN", "NN", "compound", True, False, False),
            Token("learning", "learning", "NOUN", "NN", "nsubj", True, False, False),
            Token("algorithm", "algorithm", "NOUN", "NN", "obj", True, False, False),
            Token("neural", "neural", "ADJ", "JJ", "amod", True, False, False),
            Token("network", "network", "NOUN", "NN", "obj", True, False, False),
        ]
        
        doc1 = ProcessedDocument(
            paper_id="1",
            tokens=tokens1,
            sentences=[],
            entities=[],
            dependency_tree=Mock(),
            original_text="Machine learning algorithms using neural networks for classification tasks."
        )
        documents.append(doc1)
        
        # Document 2: Natural Language Processing
        tokens2 = [
            Token("natural", "natural", "ADJ", "JJ", "amod", True, False, False),
            Token("language", "language", "NOUN", "NN", "compound", True, False, False),
            Token("processing", "processing", "NOUN", "NN", "nsubj", True, False, False),
            Token("text", "text", "NOUN", "NN", "obj", True, False, False),
            Token("analysis", "analysis", "NOUN", "NN", "obj", True, False, False),
        ]
        
        doc2 = ProcessedDocument(
            paper_id="2",
            tokens=tokens2,
            sentences=[],
            entities=[],
            dependency_tree=Mock(),
            original_text="Natural language processing techniques for text analysis and understanding."
        )
        documents.append(doc2)
        
        # Document 3: Computer Vision
        tokens3 = [
            Token("computer", "computer", "NOUN", "NN", "compound", True, False, False),
            Token("vision", "vision", "NOUN", "NN", "nsubj", True, False, False),
            Token("image", "image", "NOUN", "NN", "obj", True, False, False),
            Token("recognition", "recognition", "NOUN", "NN", "obj", True, False, False),
            Token("deep", "deep", "ADJ", "JJ", "amod", True, False, False),
        ]
        
        doc3 = ProcessedDocument(
            paper_id="3",
            tokens=tokens3,
            sentences=[],
            entities=[],
            dependency_tree=Mock(),
            original_text="Computer vision systems for image recognition using deep learning methods."
        )
        documents.append(doc3)
        
        # Document 4: Data Mining
        tokens4 = [
            Token("data", "data", "NOUN", "NN", "compound", True, False, False),
            Token("mining", "mining", "NOUN", "NN", "nsubj", True, False, False),
            Token("pattern", "pattern", "NOUN", "NN", "obj", True, False, False),
            Token("discovery", "discovery", "NOUN", "NN", "obj", True, False, False),
            Token("algorithm", "algorithm", "NOUN", "NN", "obj", True, False, False),
        ]
        
        doc4 = ProcessedDocument(
            paper_id="4",
            tokens=tokens4,
            sentences=[],
            entities=[],
            dependency_tree=Mock(),
            original_text="Data mining techniques for pattern discovery in large datasets."
        )
        documents.append(doc4)
        
        return documents
    
    @pytest.fixture
    def sample_embeddings(self):
        """Create sample embeddings for testing."""
        embeddings = []
        
        # Create 4 embeddings with 384 dimensions (typical sentence-transformer size)
        for i in range(4):
            vector = np.random.rand(384).astype(np.float32)
            vector = vector / np.linalg.norm(vector)  # Normalize
            
            embedding = Embedding(
                vector=vector,
                model_name="test-model",
                dimension=384
            )
            embeddings.append(embedding)
        
        return embeddings
    
    def test_lda_topic_discovery(self, topic_modeler, sample_documents):
        """Test LDA topic discovery functionality."""
        # Test LDA topic discovery
        topics = topic_modeler.discover_topics_lda(sample_documents)
        
        # Verify topics were discovered
        assert len(topics) >= 2
        assert len(topics) <= 5
        
        # Verify topic structure
        for topic in topics:
            assert topic.id.startswith("lda_topic_")
            assert len(topic.keywords) > 0
            assert 0.0 <= topic.coherence_score <= 1.0
            assert isinstance(topic.representative_papers, list)
    
    def test_bertopic_discovery(self, topic_modeler, sample_documents, sample_embeddings):
        """Test BERTopic discovery functionality."""
        # Test BERTopic discovery
        topics = topic_modeler.discover_topics_bert(sample_documents, sample_embeddings)
        
        # Verify topics were discovered
        assert len(topics) >= 1  # At least one topic should be found
        
        # Verify topic structure
        for topic in topics:
            assert topic.id.startswith("bert_topic_")
            assert len(topic.keywords) > 0
            assert 0.0 <= topic.coherence_score <= 1.0
            assert isinstance(topic.representative_papers, list)
    
    def test_topic_assignment(self, topic_modeler, sample_documents, sample_embeddings):
        """Test topic assignment functionality."""
        # First discover topics
        lda_topics = topic_modeler.discover_topics_lda(sample_documents)
        bert_topics = topic_modeler.discover_topics_bert(sample_documents, sample_embeddings)
        
        all_topics = lda_topics + bert_topics
        
        # Test topic assignment
        assignments = topic_modeler.assign_topics(sample_documents, all_topics)
        
        # Verify assignments
        assert len(assignments) == len(sample_documents)
        
        for assignment in assignments:
            assert assignment.paper_id in ["1", "2", "3", "4"]
            assert len(assignment.topic_assignments) > 0
            assert assignment.primary_topic in assignment.topic_assignments
            
            # Verify confidence scores sum to approximately 1.0
            total_confidence = sum(assignment.topic_assignments.values())
            assert 0.8 <= total_confidence <= 1.2  # Allow some numerical tolerance
    
    def test_complete_analysis(self, topic_modeler, sample_documents, sample_embeddings):
        """Test complete topic modeling analysis."""
        # Run complete analysis
        results = topic_modeler.analyze(sample_documents, sample_embeddings)
        
        # Verify results structure
        assert len(results.lda_topics) >= 2
        assert len(results.bert_topics) >= 1
        assert len(results.topic_assignments) == len(sample_documents)
        assert len(results.coherence_scores) > 0
        
        # Verify coherence scores
        for topic_id, score in results.coherence_scores.items():
            assert 0.0 <= score <= 1.0
    
    def test_topic_label_generation(self, topic_modeler):
        """Test topic label generation."""
        # Test with various keyword sets
        keywords1 = ["machine", "learning", "algorithm"]
        label1 = topic_modeler._generate_topic_label(keywords1, "Fallback")
        assert "Machine" in label1 and "Learning" in label1
        
        keywords2 = ["text"]
        label2 = topic_modeler._generate_topic_label(keywords2, "Fallback")
        assert label2 == "Text"
        
        keywords3 = []
        label3 = topic_modeler._generate_topic_label(keywords3, "Fallback")
        assert label3 == "Fallback"
    
    def test_optimal_topic_count_determination(self, topic_modeler, sample_documents):
        """Test optimal topic count determination."""
        # Prepare texts for testing
        tokenized_texts, dictionary = topic_modeler._prepare_texts_for_lda(sample_documents)
        
        # Test with different corpus sizes
        optimal_count = topic_modeler._determine_optimal_topic_count(
            tokenized_texts, dictionary, len(sample_documents)
        )
        
        # Should be within reasonable bounds
        assert 2 <= optimal_count <= 5
    
    def test_model_info(self, topic_modeler):
        """Test model information retrieval."""
        info = topic_modeler.get_model_info()
        
        # Verify basic info
        assert "min_topics" in info
        assert "max_topics" in info
        assert "random_state" in info
        assert info["min_topics"] == 2
        assert info["max_topics"] == 5
        assert info["random_state"] == 42
    
    def test_error_handling_empty_documents(self, topic_modeler):
        """Test error handling with empty documents."""
        empty_documents = []
        
        with pytest.raises(Exception):  # Should raise TopicModelingError
            topic_modeler.discover_topics_lda(empty_documents)
    
    def test_error_handling_invalid_embeddings(self, topic_modeler, sample_documents):
        """Test error handling with invalid embeddings."""
        # Create mismatched embeddings (wrong count)
        invalid_embeddings = [
            Embedding(
                vector=np.random.rand(384).astype(np.float32),
                model_name="test-model",
                dimension=384
            )
        ]  # Only 1 embedding for 4 documents
        
        # Should handle gracefully or raise appropriate error
        try:
            topic_modeler.discover_topics_bert(sample_documents, invalid_embeddings)
        except Exception as e:
            # Should be a meaningful error
            assert "BERTopic" in str(e) or "embedding" in str(e).lower()


class TestTopicModelingIntegration:
    """Integration tests for topic modeling with other components."""
    
    def test_topic_modeling_with_pipeline_integration(self):
        """Test that topic modeling integrates properly with the pipeline."""
        # This is a placeholder for integration testing
        # In a real scenario, this would test the full pipeline
        pass
    
    def test_topic_coherence_calculation(self):
        """Test topic coherence calculation."""
        # This would test coherence metrics in detail
        pass
    
    def test_ensemble_topic_assignment(self):
        """Test ensemble approach combining LDA and BERTopic."""
        # This would test the weighted combination of LDA and BERTopic results
        pass


if __name__ == "__main__":
    pytest.main([__file__])