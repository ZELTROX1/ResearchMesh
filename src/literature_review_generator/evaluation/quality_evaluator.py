"""
Quality evaluation helpers for generated reviews.
"""

from __future__ import annotations

import logging
import math
import re
from difflib import SequenceMatcher
from typing import Dict, List

try:
    from bert_score import score as bert_score
except Exception:  # pragma: no cover - optional dependency
    bert_score = None

try:
    from rouge_score import rouge_scorer
except Exception:  # pragma: no cover - optional dependency
    rouge_scorer = None

from ..core.interfaces import IQualityEvaluator, QualityEvaluationError
from ..core.models import LiteratureReview


logger = logging.getLogger(__name__)


class QualityEvaluator(IQualityEvaluator):
    """Evaluate generated review quality with graceful local fallbacks."""

    def compute_rouge_scores(
        self,
        generated_text: str,
        reference_texts: List[str],
    ) -> Dict[str, float]:
        """Compute aggregate ROUGE scores against available references."""
        if not generated_text.strip() or not reference_texts:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

        try:
            if rouge_scorer is None:
                return self._fallback_rouge_scores(generated_text, reference_texts)

            scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
            aggregates = {"rouge1": [], "rouge2": [], "rougeL": []}

            for reference in reference_texts:
                scores = scorer.score(reference, generated_text)
                for metric in aggregates:
                    aggregates[metric].append(scores[metric].fmeasure)

            return {
                metric: float(sum(values) / len(values)) if values else 0.0
                for metric, values in aggregates.items()
            }
        except Exception as exc:
            logger.warning("ROUGE computation failed, using lexical fallback: %s", exc)
            return self._fallback_rouge_scores(generated_text, reference_texts)

    def _fallback_rouge_scores(self, generated_text: str, reference_texts: List[str]) -> Dict[str, float]:
        generated_tokens = self._tokenize(generated_text)
        if not generated_tokens:
            return {"rouge1": 0.0, "rouge2": 0.0, "rougeL": 0.0}

        rouge1_scores = []
        rouge2_scores = []
        rouge_l_scores = []

        generated_bigrams = self._ngrams(generated_tokens, 2)

        for reference in reference_texts:
            reference_tokens = self._tokenize(reference)
            if not reference_tokens:
                continue

            reference_bigrams = self._ngrams(reference_tokens, 2)
            rouge1_scores.append(self._overlap_ratio(generated_tokens, reference_tokens))
            rouge2_scores.append(self._overlap_ratio(generated_bigrams, reference_bigrams))
            rouge_l_scores.append(SequenceMatcher(None, reference, generated_text).ratio())

        return {
            "rouge1": float(sum(rouge1_scores) / len(rouge1_scores)) if rouge1_scores else 0.0,
            "rouge2": float(sum(rouge2_scores) / len(rouge2_scores)) if rouge2_scores else 0.0,
            "rougeL": float(sum(rouge_l_scores) / len(rouge_l_scores)) if rouge_l_scores else 0.0,
        }

    def compute_bert_score(self, generated_text: str, reference_texts: List[str]) -> float:
        """Compute BERTScore or a deterministic lexical fallback."""
        if not generated_text.strip() or not reference_texts:
            return 0.0

        try:
            if bert_score is None:
                return self._fallback_semantic_score(generated_text, reference_texts)

            _, _, f1_scores = bert_score(
                [generated_text] * len(reference_texts),
                reference_texts,
                lang="en",
                verbose=False,
            )
            return float(f1_scores.mean().item())
        except Exception as exc:
            logger.warning("BERTScore computation failed, using lexical fallback: %s", exc)
            return self._fallback_semantic_score(generated_text, reference_texts)

    def evaluate_coherence(self, review: LiteratureReview) -> float:
        """Estimate coherence from section structure and topical continuity."""
        section_texts = [review.introduction]
        section_texts.extend(section.content for section in review.thematic_sections)
        section_texts.append(review.methodology_comparison)
        section_texts.append(review.research_gaps)
        section_texts.append(review.conclusion)
        section_texts = [text.strip() for text in section_texts if text and text.strip()]

        if len(section_texts) < 2:
            return 0.0

        transition_score = 0.0
        for left, right in zip(section_texts, section_texts[1:]):
            transition_score += self._overlap_ratio(self._tokenize(left), self._tokenize(right))

        transition_score /= max(len(section_texts) - 1, 1)

        structure_bonus = 0.2 if review.introduction and review.conclusion else 0.0
        section_bonus = min(0.2, 0.05 * len(review.thematic_sections))
        length_penalty = 0.0 if review.total_word_count >= 300 else 0.1

        score = transition_score + structure_bonus + section_bonus - length_penalty
        return float(min(1.0, max(0.0, score)))

    def evaluate_citation_coverage(self, review: LiteratureReview) -> float:
        """Evaluate citation coverage using the review metadata and bibliography."""
        return float(min(1.0, max(0.0, review.citation_coverage)))

    def evaluate(self, generated_text: str, reference_texts: List[str], review: LiteratureReview) -> Dict[str, float]:
        """Convenience helper for computing all high-level quality metrics."""
        rouge_scores = self.compute_rouge_scores(generated_text, reference_texts)
        bert = self.compute_bert_score(generated_text, reference_texts)
        coherence = self.evaluate_coherence(review)
        coverage = self.evaluate_citation_coverage(review)
        return {
            **rouge_scores,
            "bert_score": bert,
            "coherence_score": coherence,
            "citation_coverage": coverage,
        }

    def _fallback_semantic_score(self, generated_text: str, reference_texts: List[str]) -> float:
        generated_tokens = self._tokenize(generated_text)
        if not generated_tokens:
            return 0.0

        scores = []
        for reference in reference_texts:
            reference_tokens = self._tokenize(reference)
            overlap = self._overlap_ratio(generated_tokens, reference_tokens)
            ratio = SequenceMatcher(None, reference, generated_text).ratio()
            scores.append((overlap + ratio) / 2)

        return float(sum(scores) / len(scores)) if scores else 0.0

    def _tokenize(self, text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9]+", text.lower())

    def _ngrams(self, tokens: List[str], n: int) -> List[str]:
        if len(tokens) < n:
            return []
        return [" ".join(tokens[index:index + n]) for index in range(len(tokens) - n + 1)]

    def _overlap_ratio(self, left: List[str], right: List[str]) -> float:
        if not left or not right:
            return 0.0
        left_counts = {}
        for token in left:
            left_counts[token] = left_counts.get(token, 0) + 1

        overlap = 0
        for token in right:
            count = left_counts.get(token, 0)
            if count > 0:
                overlap += 1
                left_counts[token] = count - 1

        denominator = max(len(left), len(right))
        if denominator == 0:
            return 0.0
        return overlap / denominator
