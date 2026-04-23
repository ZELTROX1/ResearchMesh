#!/usr/bin/env python3
"""
Debug script to test the literature review generator with short abstracts.
"""

import logging
from src.literature_review_generator.core.models import ResearchPaper
from src.literature_review_generator.preprocessing.spacy_preprocessor import SpacyPreprocessor
from src.literature_review_generator.analysis.statistical_analyzer import StatisticalAnalyzer
from src.literature_review_generator.analysis.semantic_analyzer import SemanticAnalyzer
from src.literature_review_generator.analysis.topic_modeler import TopicModeler

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_short_abstracts():
    """Test with short abstracts to debug the issue."""
    
    # Create sample papers with longer, more realistic abstracts
    papers = [
        ResearchPaper(
            id="paper_1",
            title="Machine Learning Applications in Healthcare",
            authors=["Smith, J.", "Johnson, A."],
            year=2023,
            abstract="This research investigates machine learning algorithms for healthcare applications. We developed neural network models for medical diagnosis and treatment recommendation. The study evaluates various deep learning approaches including convolutional neural networks and recurrent neural networks. Our experimental results demonstrate significant improvements in diagnostic accuracy compared to traditional methods. The proposed system achieves 95% accuracy on medical image classification tasks.",
            doi="10.1000/test1"
        ),
        ResearchPaper(
            id="paper_2",
            title="Natural Language Processing for Scientific Literature",
            authors=["Brown, K.", "Davis, L."],
            year=2023,
            abstract="We present a comprehensive study of natural language processing techniques for analyzing scientific literature. The research focuses on text mining, information extraction, and knowledge discovery from research papers. Our approach uses transformer-based models for document classification and entity recognition. The system processes large corpora of scientific texts and extracts meaningful insights. Experimental validation shows superior performance compared to baseline methods.",
            doi="10.1000/test2"
        ),
        ResearchPaper(
            id="paper_3",
            title="Computer Vision for Autonomous Systems",
            authors=["Wilson, M.", "Taylor, R."],
            year=2023,
            abstract="This paper explores computer vision algorithms for autonomous vehicle navigation and control systems. We develop advanced image processing techniques for object detection and scene understanding. The research includes deep learning models for real-time perception and decision making. Our approach combines convolutional neural networks with reinforcement learning for optimal performance. The experimental results demonstrate robust performance in various driving scenarios and environmental conditions.",
            doi="10.1000/test3"
        )
    ]
    
    try:
        # Test preprocessing
        logger.info("Testing preprocessing...")
        preprocessor = SpacyPreprocessor()
        processed_docs = preprocessor.process_corpus(papers)
        logger.info(f"Preprocessing successful: {len(processed_docs)} documents processed")
        
        # Print token information for debugging
        for doc in processed_docs:
            valid_tokens = [t for t in doc.tokens if t.is_alpha and not t.is_stop and len(t.lemma) > 1]
            logger.info(f"Paper {doc.paper_id}: {len(doc.tokens)} total tokens, {len(valid_tokens)} valid tokens")
            logger.info(f"Sample valid tokens: {[t.lemma for t in valid_tokens[:10]]}")
        
        # Test statistical analysis
        logger.info("Testing statistical analysis...")
        statistical_analyzer = StatisticalAnalyzer()
        statistical_results = statistical_analyzer.analyze(processed_docs)
        logger.info(f"Statistical analysis successful: TF-IDF matrix shape {statistical_results.tfidf_matrix.shape}")
        
        # Test semantic analysis
        logger.info("Testing semantic analysis...")
        semantic_analyzer = SemanticAnalyzer()
        semantic_results = semantic_analyzer.analyze(processed_docs)
        logger.info(f"Semantic analysis successful: {len(semantic_results.embeddings)} embeddings generated")
        
        # Test topic modeling
        logger.info("Testing topic modeling...")
        topic_modeler = TopicModeler(min_topics=2, max_topics=3, random_state=42)
        topic_results = topic_modeler.analyze(processed_docs, semantic_results.embeddings)
        logger.info(f"Topic modeling successful: {len(topic_results.lda_topics)} LDA topics, {len(topic_results.bert_topics)} BERTopic topics")
        
        logger.info("All tests passed successfully!")
        
    except Exception as e:
        logger.error(f"Test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_short_abstracts()