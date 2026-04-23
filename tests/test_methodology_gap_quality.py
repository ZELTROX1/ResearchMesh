"""
Focused tests for methodology extraction, gap detection, and quality evaluation.
"""

from datetime import datetime

import numpy as np

from literature_review_generator.analysis.gap_detector import GapDetector
from literature_review_generator.analysis.methodology_extractor import MethodologyExtractor
from literature_review_generator.core.models import (
    Citation,
    CitationStyle,
    DependencyTree,
    Embedding,
    GapType,
    Keyword,
    LiteratureReview,
    Methodology,
    NamedEntity,
    ProcessedDocument,
    ReviewMetadata,
    SemanticResults,
    Sentence,
    StatisticalResults,
    StudyType,
    ThematicSection,
    Token,
    Topic,
    TopicAssignment,
    TopicResults,
)
from literature_review_generator.evaluation.quality_evaluator import QualityEvaluator


def _build_document(paper_id: str, text: str) -> ProcessedDocument:
    words = [word.strip(".,") for word in text.split()]
    tokens = [
        Token(
            text=word,
            lemma=word.lower(),
            pos="NOUN",
            tag="NN",
            dep="dep",
            is_alpha=word.isalpha(),
            is_stop=word.lower() in {"the", "and", "of", "for", "in", "a", "an", "with", "this", "we"},
            is_punct=False,
        )
        for word in words
    ]
    root = tokens[0]
    return ProcessedDocument(
        paper_id=paper_id,
        tokens=tokens,
        sentences=[Sentence(text=text, tokens=tokens, entities=[], start=0, end=len(text))],
        entities=[],
        dependency_tree=DependencyTree(root=root, relations=[]),
        original_text=text,
    )


def _build_analysis_results(topic_results: TopicResults):
    return topic_results


def test_methodology_extractor_detects_study_type_sample_size_and_conflicts():
    extractor = MethodologyExtractor()
    documents = [
        _build_document(
            "paper_1",
            "This experimental study evaluated a classification model on a sample of 120 participants using logistic regression.",
        ),
        _build_document(
            "paper_2",
            "This observational survey examined the same classification task with 500 participants and regression analysis.",
        ),
        _build_document(
            "paper_3",
            "We present a computational simulation and benchmark evaluation for machine learning models on a public dataset.",
        ),
    ]

    results = extractor.analyze(documents)

    assert len(results.methodologies) == 3
    assert results.methodologies["paper_1"].study_type == StudyType.EXPERIMENTAL
    assert results.methodologies["paper_1"].sample_size == 120
    assert "classification" in results.methodologies["paper_1"].analytical_approach
    assert results.similarity_matrix.shape == (3, 3)
    assert any({"paper_1", "paper_2"} == {left, right} for left, right, _ in results.conflicts)


def test_gap_detector_finds_explicit_thematic_methodological_and_empirical_gaps():
    extractor = MethodologyExtractor()
    documents = [
        _build_document(
            "paper_1",
            "This experimental study improved classification accuracy on medical imaging tasks. Future work should address limited demographic diversity.",
        ),
        _build_document(
            "paper_2",
            "This observational study reported no significant improvement for classification accuracy on medical imaging tasks and highlighted a lack of longitudinal evidence.",
        ),
        _build_document(
            "paper_3",
            "We present a computational simulation benchmark for autonomous systems with a limited sample of 25 environments.",
        ),
    ]
    methodology_results = extractor.analyze(documents)

    topic_results = TopicResults(
        lda_topics=[
            Topic(
                id="lda_topic_0",
                label="Medical Imaging",
                keywords=["medical", "imaging", "classification"],
                coherence_score=0.7,
                representative_papers=["paper_1", "paper_2"],
            ),
            Topic(
                id="lda_topic_1",
                label="Autonomous Systems",
                keywords=["autonomous", "systems", "simulation"],
                coherence_score=0.6,
                representative_papers=["paper_3"],
            ),
        ],
        bert_topics=[],
        topic_assignments=[
            TopicAssignment(paper_id="paper_1", topic_assignments={"lda_topic_0": 1.0}, primary_topic="lda_topic_0"),
            TopicAssignment(paper_id="paper_2", topic_assignments={"lda_topic_0": 1.0}, primary_topic="lda_topic_0"),
            TopicAssignment(paper_id="paper_3", topic_assignments={"lda_topic_1": 1.0}, primary_topic="lda_topic_1"),
        ],
        coherence_scores={"lda_topic_0": 0.7, "lda_topic_1": 0.6},
    )

    detector = GapDetector()
    gap_results = detector.analyze(documents, topic_results, methodology_results)

    assert gap_results.detected_gaps
    assert "Autonomous Systems" in gap_results.underexplored_themes
    assert any(gap.gap_type == GapType.THEMATIC for gap in gap_results.detected_gaps)
    assert any(gap.gap_type == GapType.METHODOLOGICAL for gap in gap_results.detected_gaps)
    assert any(gap.gap_type == GapType.EMPIRICAL for gap in gap_results.detected_gaps)


def test_quality_evaluator_returns_scores_in_range():
    evaluator = QualityEvaluator()
    metadata = ReviewMetadata(
        generation_time=datetime.now(),
        corpus_size=2,
        processing_time=1.2,
        model_versions={"synthesis_engine": "template"},
    )
    review = LiteratureReview(
        introduction="This review synthesizes machine learning studies in healthcare.",
        thematic_sections=[
            ThematicSection(
                title="Medical Imaging",
                content="Studies on medical imaging report improvements in classification and benchmarking across datasets.",
                topic_ids=["topic_1"],
                cited_papers=["paper_1"],
            )
        ],
        methodology_comparison="Experimental and observational studies use related classification pipelines but differ in evidence strength.",
        research_gaps="Methodological gaps remain around dataset diversity and longitudinal validation.",
        conclusion="The literature is promising but still incomplete.",
        bibliography=[
            Citation(
                paper_id="paper_1",
                citation_key="Smith2023",
                formatted_citation="Smith, J. (2023). Example.",
                style=CitationStyle.APA,
                authors=["Smith, J."],
                year=2023,
                title="Example",
            )
        ],
        metadata=metadata,
    )

    generated_text = " ".join(
        [
            review.introduction,
            review.thematic_sections[0].content,
            review.methodology_comparison,
            review.research_gaps,
            review.conclusion,
        ]
    )
    reference_texts = [
        "Machine learning studies in healthcare report classification improvements and benchmarking gains.",
        "Dataset diversity and longitudinal validation remain important open issues.",
    ]

    rouge_scores = evaluator.compute_rouge_scores(generated_text, reference_texts)
    bert_score = evaluator.compute_bert_score(generated_text, reference_texts)
    coherence = evaluator.evaluate_coherence(review)
    coverage = evaluator.evaluate_citation_coverage(review)

    assert set(rouge_scores) == {"rouge1", "rouge2", "rougeL"}
    assert all(0.0 <= score <= 1.0 for score in rouge_scores.values())
    assert 0.0 <= bert_score <= 1.0
    assert 0.0 <= coherence <= 1.0
    assert coverage == 0.5
