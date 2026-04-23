"""Tests for performance-oriented behavior in preprocessing and semantic analysis."""

import numpy as np

from literature_review_generator.analysis.semantic_analyzer import SemanticAnalyzer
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


def test_semantic_analyzer_adapts_batch_size_for_large_corpus(monkeypatch):
    def _fake_load_model(self):
        self.model = None
        self.embedding_dim = 384
        self.model_name = "deterministic-hash-embedding"

    monkeypatch.setattr(SemanticAnalyzer, "_load_model", _fake_load_model)

    analyzer = SemanticAnalyzer(batch_size=128)
    analyzer.batch_processing_threshold = 10
    analyzer.memory_limit_bytes = 128 * 1024 * 1024

    effective_batch_size = analyzer._calculate_effective_batch_size(corpus_size=200)

    assert effective_batch_size < 128
    assert effective_batch_size >= 8


def test_semantic_embedding_generation_reuses_cache(monkeypatch):
    def _fake_load_model(self):
        self.model = None
        self.embedding_dim = 16
        self.model_name = "deterministic-hash-embedding"

    monkeypatch.setattr(SemanticAnalyzer, "_load_model", _fake_load_model)

    analyzer = SemanticAnalyzer(batch_size=4)

    documents = [
        _build_document("paper_1", "This study evaluates transformer embeddings for biology abstracts."),
        _build_document("paper_2", "This study evaluates transformer embeddings for chemistry abstracts."),
    ]

    first_pass = analyzer.generate_embeddings(documents)
    cache_size_after_first = len(analyzer.embeddings_cache)

    second_pass = analyzer.generate_embeddings(documents)
    cache_size_after_second = len(analyzer.embeddings_cache)

    assert len(first_pass) == len(second_pass) == 2
    assert cache_size_after_first == 2
    assert cache_size_after_second == 2
    assert np.allclose(first_pass[0].vector, second_pass[0].vector)
    assert np.allclose(first_pass[1].vector, second_pass[1].vector)
