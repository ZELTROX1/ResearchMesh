"""Tests for TF-IDF fallback behavior on tiny/sparse corpora."""

from literature_review_generator.analysis.statistical_analyzer import StatisticalAnalyzer
from literature_review_generator.core.models import DependencyTree, ProcessedDocument, Sentence, Token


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
            is_stop=False,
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


def test_tfidf_fallback_handles_short_sparse_documents():
    analyzer = StatisticalAnalyzer(min_df=2, max_df=0.5, ngram_range=(1, 2))

    # Intentionally tiny/sparse corpus that would normally prune all terms.
    documents = [
        _build_document("paper_1", "alpha beta"),
        _build_document("paper_2", "gamma delta"),
        _build_document("paper_3", "epsilon zeta"),
    ]

    results = analyzer.analyze(documents)

    assert results.tfidf_matrix.shape[0] == 3
    assert results.tfidf_matrix.shape[1] > 0
    assert len(results.keywords) > 0
