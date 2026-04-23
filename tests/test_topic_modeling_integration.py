"""
Integration tests for topic modeling with other pipeline components.

This module tests the integration of topic modeling with preprocessing,
statistical analysis, and semantic analysis components.
"""

import pytest
import numpy as np
from unittest.mock import Mock

from src.literature_review_generator.analysis.topic_modeler import TopicModeler
from src.literature_review_generator.analysis.statistical_analyzer import StatisticalAnalyzer
from src.literature_review_generator.analysis.semantic_analyzer import SemanticAnalyzer
from src.literature_review_generator.preprocessing.spacy_preprocessor import SpacyPreprocessor
from src.literature_review_generator.core.models import ResearchPaper


class TestTopicModelingIntegration:
    """Integration tests for topic modeling with other components."""
    
    @pytest.fixture
    def sample_papers(self):
        """Create sample research papers for testing."""
        papers = [
            ResearchPaper(
                id="1",
                title="Machine Learning Algorithms for Classification",
                authors=["Smith, J.", "Johnson, A."],
                year=2023,
                abstract="This paper presents a comprehensive study of machine learning algorithms for classification tasks. We evaluate various approaches including support vector machines, random forests, and neural networks on multiple datasets. Our results show that ensemble methods achieve the best performance across different domains.",
                doi="10.1000/test1"
            ),
            ResearchPaper(
                id="2", 
                title="Natural Language Processing with Deep Learning",
                authors=["Brown, K.", "Davis, L."],
                year=2023,
                abstract="We explore the application of deep learning techniques to natural language processing tasks. Our approach uses transformer-based models for text classification, named entity recognition, and sentiment analysis. The proposed method achieves state-of-the-art results on benchmark datasets.",
                doi="10.1000/test2"
            ),
            ResearchPaper(
                id="3",
                title="Computer Vision for Medical Image Analysis", 
                authors=["Wilson, M.", "Taylor, R."],
                year=2023,
                abstract="This study investigates the use of computer vision techniques for medical image analysis. We develop convolutional neural networks for automated diagnosis of diseases from radiological images. Our system demonstrates high accuracy in detecting abnormalities and assists medical professionals in diagnosis.",
                doi="10.1000/test3"
            ),
            ResearchPaper(
                id="4",
                title="Data Mining Techniques for Business Intelligence",
                authors=["Anderson, P.", "Clark, S."],
                year=2023,
                abstract="We present novel data mining techniques for extracting business intelligence from large datasets. Our approach combines clustering algorithms with association rule mining to discover hidden patterns in customer behavior. The results provide valuable insights for strategic decision making.",
                doi="10.1000/test4"
            ),
            ResearchPaper(
                id="5",
                title="Reinforcement Learning for Autonomous Systems",
                authors=["Garcia, M.", "Rodriguez, C."],
                year=2023,
                abstract="This paper explores reinforcement learning algorithms for autonomous systems control. We develop deep Q-learning networks for robot navigation and decision making in complex environments. Our experimental results demonstrate improved performance compared to traditional control methods.",
                doi="10.1000/test5"
            )
        ]
        return papers
    
    def test_full_pipeline_integration(self, sample_papers):
        """Test topic modeling integration with the full analysis pipeline."""
        # Initialize components
        preprocessor = SpacyPreprocessor()
        statistical_analyzer = StatisticalAnalyzer()
        semantic_analyzer = SemanticAnalyzer()
        topic_modeler = TopicModeler(min_topics=2, max_topics=4, random_state=42)
        
        # Step 1: Preprocessing
        processed_documents = preprocessor.process_corpus(sample_papers)
        assert len(processed_documents) == len(sample_papers)
        
        # Step 2: Statistical Analysis
        statistical_results = statistical_analyzer.analyze(processed_documents)
        assert statistical_results.tfidf_matrix is not None
        assert len(statistical_results.keywords) > 0
        
        # Step 3: Semantic Analysis
        semantic_results = semantic_analyzer.analyze(processed_documents)
        assert len(semantic_results.embeddings) == len(processed_documents)
        
        # Step 4: Topic Modeling
        topic_results = topic_modeler.analyze(processed_documents, semantic_results.embeddings)
        
        # Verify topic modeling results
        assert len(topic_results.lda_topics) >= 2
        assert len(topic_results.bert_topics) >= 1
        assert len(topic_results.topic_assignments) == len(processed_documents)
        
        # Verify topic assignments
        for assignment in topic_results.topic_assignments:
            assert assignment.paper_id in [str(i+1) for i in range(len(sample_papers))]
            assert len(assignment.topic_assignments) > 0
            assert assignment.primary_topic in assignment.topic_assignments
        
        # Verify coherence scores
        for topic_id, score in topic_results.coherence_scores.items():
            assert 0.0 <= score <= 1.0
    
    def test_topic_modeling_with_statistical_features(self, sample_papers):
        """Test that topic modeling can use statistical analysis features."""
        # Initialize components
        preprocessor = SpacyPreprocessor()
        statistical_analyzer = StatisticalAnalyzer()
        topic_modeler = TopicModeler(min_topics=2, max_topics=3, random_state=42)
        
        # Process documents
        processed_documents = preprocessor.process_corpus(sample_papers)
        statistical_results = statistical_analyzer.analyze(processed_documents)
        
        # Verify TF-IDF matrix can be used for LDA
        assert statistical_results.tfidf_matrix is not None
        assert statistical_results.tfidf_matrix.shape[0] == len(processed_documents)
        
        # Run LDA topic discovery
        lda_topics = topic_modeler.discover_topics_lda(processed_documents)
        
        # Verify LDA topics
        assert len(lda_topics) >= 2
        for topic in lda_topics:
            assert len(topic.keywords) > 0
            assert 0.0 <= topic.coherence_score <= 1.0
    
    def test_topic_modeling_with_semantic_features(self, sample_papers):
        """Test that topic modeling can use semantic analysis features."""
        # Initialize components
        preprocessor = SpacyPreprocessor()
        semantic_analyzer = SemanticAnalyzer()
        topic_modeler = TopicModeler(min_topics=2, max_topics=3, random_state=42)
        
        # Process documents
        processed_documents = preprocessor.process_corpus(sample_papers)
        semantic_results = semantic_analyzer.analyze(processed_documents)
        
        # Verify embeddings can be used for BERTopic
        assert len(semantic_results.embeddings) == len(processed_documents)
        for embedding in semantic_results.embeddings:
            assert embedding.vector.shape[0] > 0
            assert embedding.dimension > 0
        
        # Run BERTopic discovery
        bert_topics = topic_modeler.discover_topics_bert(processed_documents, semantic_results.embeddings)
        
        # Verify BERTopic topics
        assert len(bert_topics) >= 1
        for topic in bert_topics:
            assert len(topic.keywords) > 0
            assert 0.0 <= topic.coherence_score <= 1.0
    
    def test_topic_assignment_consistency(self, sample_papers):
        """Test that topic assignments are consistent across runs."""
        # Initialize components with fixed random state
        preprocessor = SpacyPreprocessor()
        semantic_analyzer = SemanticAnalyzer()
        topic_modeler1 = TopicModeler(min_topics=2, max_topics=3, random_state=42)
        topic_modeler2 = TopicModeler(min_topics=2, max_topics=3, random_state=42)
        
        # Process documents
        processed_documents = preprocessor.process_corpus(sample_papers)
        semantic_results = semantic_analyzer.analyze(processed_documents)
        
        # Run topic modeling twice
        results1 = topic_modeler1.analyze(processed_documents, semantic_results.embeddings)
        results2 = topic_modeler2.analyze(processed_documents, semantic_results.embeddings)
        
        # Verify consistency (should be similar due to fixed random state)
        assert len(results1.lda_topics) == len(results2.lda_topics)
        assert len(results1.topic_assignments) == len(results2.topic_assignments)
    
    def test_topic_modeling_scalability(self):
        """Test topic modeling with different corpus sizes."""
        # Test with minimal corpus (3 papers)
        small_papers = [
            ResearchPaper(
                id="1",
                title="Machine Learning Study",
                authors=["Author A"],
                year=2023,
                abstract="This paper studies machine learning algorithms for data analysis and pattern recognition in various domains.",
                doi="10.1000/small1"
            ),
            ResearchPaper(
                id="2",
                title="Deep Learning Research",
                authors=["Author B"],
                year=2023,
                abstract="We investigate deep learning techniques for computer vision and natural language processing applications.",
                doi="10.1000/small2"
            ),
            ResearchPaper(
                id="3",
                title="Data Science Methods",
                authors=["Author C"],
                year=2023,
                abstract="This study presents data science methodologies for business intelligence and predictive analytics.",
                doi="10.1000/small3"
            )
        ]
        
        # Initialize components
        preprocessor = SpacyPreprocessor()
        semantic_analyzer = SemanticAnalyzer()
        topic_modeler = TopicModeler(min_topics=2, max_topics=3, random_state=42)
        
        # Process small corpus
        processed_documents = preprocessor.process_corpus(small_papers)
        semantic_results = semantic_analyzer.analyze(processed_documents)
        topic_results = topic_modeler.analyze(processed_documents, semantic_results.embeddings)
        
        # Verify it works with small corpus
        assert len(topic_results.lda_topics) >= 2
        assert len(topic_results.bert_topics) >= 1
        assert len(topic_results.topic_assignments) == 3
    
    def test_topic_quality_metrics(self, sample_papers):
        """Test that topic modeling produces quality metrics."""
        # Initialize components
        preprocessor = SpacyPreprocessor()
        semantic_analyzer = SemanticAnalyzer()
        topic_modeler = TopicModeler(min_topics=2, max_topics=4, random_state=42)
        
        # Process documents
        processed_documents = preprocessor.process_corpus(sample_papers)
        semantic_results = semantic_analyzer.analyze(processed_documents)
        topic_results = topic_modeler.analyze(processed_documents, semantic_results.embeddings)
        
        # Verify quality metrics
        assert len(topic_results.coherence_scores) > 0
        
        # Check that all topics have coherence scores
        all_topic_ids = set()
        for topic in topic_results.lda_topics + topic_results.bert_topics:
            all_topic_ids.add(topic.id)
        
        for topic_id in all_topic_ids:
            assert topic_id in topic_results.coherence_scores
            assert 0.0 <= topic_results.coherence_scores[topic_id] <= 1.0
    
    def test_topic_modeling_error_handling(self):
        """Test error handling in topic modeling integration."""
        topic_modeler = TopicModeler()
        
        # Test with empty documents
        with pytest.raises(Exception):
            topic_modeler.discover_topics_lda([])
        
        # Test with mismatched embeddings
        from src.literature_review_generator.core.models import ProcessedDocument, Token, Embedding
        
        doc = ProcessedDocument(
            paper_id="1",
            tokens=[Token("test", "test", "NOUN", "NN", "nsubj", True, False, False)],
            sentences=[],
            entities=[],
            dependency_tree=Mock(),
            original_text="Test document"
        )
        
        # Wrong number of embeddings
        embeddings = []  # Empty embeddings for 1 document
        
        try:
            topic_modeler.discover_topics_bert([doc], embeddings)
        except Exception as e:
            # Should handle gracefully
            assert "BERTopic" in str(e) or "embedding" in str(e).lower()


if __name__ == "__main__":
    pytest.main([__file__])