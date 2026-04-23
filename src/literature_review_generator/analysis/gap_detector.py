"""
Research gap detection utilities.

This module combines explicit limitation extraction with lightweight coverage
analysis so the main pipeline can surface thematic, methodological, and
empirical gaps from the corpus.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from itertools import combinations
from typing import Dict, List, Set, Tuple

from ..core.interfaces import GapDetectionError, IGapDetector
from ..core.models import (
    GapResults,
    GapType,
    MethodologyResults,
    ProcessedDocument,
    ResearchGap,
    StudyType,
    TopicResults,
)


logger = logging.getLogger(__name__)


class GapDetector(IGapDetector):
    """Detect explicit and inferred research gaps from analysis outputs."""

    LIMITATION_MARKERS = [
        "limited",
        "limitation",
        "future work",
        "further research",
        "remains unclear",
        "underexplored",
        "lack of",
        "not addressed",
        "few studies",
        "challenge",
    ]

    POSITIVE_FINDING_MARKERS = [
        "improve",
        "improved",
        "effective",
        "outperform",
        "significant increase",
        "high accuracy",
        "better performance",
    ]

    NEGATIVE_FINDING_MARKERS = [
        "no significant",
        "limited effectiveness",
        "decrease",
        "ineffective",
        "poor performance",
        "challenge",
        "fails to",
    ]

    def detect_explicit_gaps(self, documents: List[ProcessedDocument]) -> List[ResearchGap]:
        """Extract explicitly stated limitations or future-work statements."""
        gaps: List[ResearchGap] = []

        for document in documents:
            for sentence in self._split_sentences(document.original_text):
                lowered = sentence.lower()
                if not any(marker in lowered for marker in self.LIMITATION_MARKERS):
                    continue

                gap_type = self._categorize_gap(lowered)
                severity = 0.65 if "future work" in lowered or "underexplored" in lowered else 0.55
                gaps.append(
                    ResearchGap(
                        gap_type=gap_type,
                        description=f"Explicit limitation identified in paper {document.paper_id}: {sentence.strip()}",
                        supporting_evidence=[sentence.strip()],
                        affected_papers=[document.paper_id],
                        severity=severity,
                    )
                )

        return gaps

    def infer_coverage_gaps(
        self,
        topic_results: TopicResults,
        methodology_results: MethodologyResults,
    ) -> List[ResearchGap]:
        """Infer research gaps from topic and methodology coverage."""
        inferred_gaps: List[ResearchGap] = []
        topic_lookup = {
            topic.id: topic
            for topic in topic_results.lda_topics + topic_results.bert_topics
        }

        topic_counts = Counter(
            assignment.primary_topic
            for assignment in topic_results.topic_assignments
            if assignment.primary_topic
        )

        for topic_id, topic in topic_lookup.items():
            topic_count = topic_counts.get(topic_id, 0)
            if topic_count < 3:
                inferred_gaps.append(
                    ResearchGap(
                        gap_type=GapType.THEMATIC,
                        description=f"Theme '{topic.label}' is underexplored with only {topic_count} assigned paper(s).",
                        supporting_evidence=[f"Representative terms: {', '.join(topic.keywords[:5])}"],
                        affected_papers=topic.representative_papers,
                        severity=0.75 if topic_count == 0 else 0.65,
                    )
                )

        methodology_counts = Counter(
            methodology.study_type for methodology in methodology_results.methodologies.values()
        )
        total_methodologies = max(len(methodology_results.methodologies), 1)

        for study_type in StudyType:
            count = methodology_counts.get(study_type, 0)
            if count == 0 or count / total_methodologies < 0.2:
                inferred_gaps.append(
                    ResearchGap(
                        gap_type=GapType.METHODOLOGICAL,
                        description=f"{study_type.value.title()} approaches are underrepresented in the corpus.",
                        supporting_evidence=[f"Observed {count} paper(s) using this methodology."],
                        affected_papers=[],
                        severity=0.7 if count == 0 else 0.55,
                    )
                )

        for paper1_id, paper2_id, conflict_description in methodology_results.conflicts:
            inferred_gaps.append(
                ResearchGap(
                    gap_type=GapType.METHODOLOGICAL,
                    description=f"Methodological conflict requires further study between {paper1_id} and {paper2_id}.",
                    supporting_evidence=[conflict_description],
                    affected_papers=[paper1_id, paper2_id],
                    severity=0.72,
                )
            )

        return inferred_gaps

    def analyze(
        self,
        documents: List[ProcessedDocument],
        topic_results: TopicResults,
        methodology_results: MethodologyResults,
    ) -> GapResults:
        """Run the full gap detection workflow."""
        try:
            explicit_gaps = self.detect_explicit_gaps(documents)
            inferred_gaps = self.infer_coverage_gaps(topic_results, methodology_results)
            contradiction_gaps = self._detect_contradictory_findings(documents)

            all_gaps = self._deduplicate_gaps(explicit_gaps + inferred_gaps + contradiction_gaps)
            underexplored_themes = self._find_underexplored_theme_labels(topic_results)
            coverage_analysis = self._build_coverage_analysis(topic_results, methodology_results)

            return GapResults(
                detected_gaps=all_gaps,
                coverage_analysis=coverage_analysis,
                underexplored_themes=underexplored_themes,
            )
        except Exception as exc:
            raise GapDetectionError(f"Gap detection failed: {exc}") from exc

    def _detect_contradictory_findings(self, documents: List[ProcessedDocument]) -> List[ResearchGap]:
        gaps: List[ResearchGap] = []
        document_signals = [self._extract_document_signal(document) for document in documents]

        for signal1, signal2 in combinations(document_signals, 2):
            if signal1["polarity"] == "neutral" or signal2["polarity"] == "neutral":
                continue
            if signal1["polarity"] == signal2["polarity"]:
                continue

            overlap = signal1["keywords"] & signal2["keywords"]
            if len(overlap) < 2:
                continue

            gaps.append(
                ResearchGap(
                    gap_type=GapType.EMPIRICAL,
                    description=(
                        "Potentially contradictory findings detected for overlapping concepts: "
                        + ", ".join(sorted(list(overlap))[:4])
                    ),
                    supporting_evidence=[
                        signal1["evidence"],
                        signal2["evidence"],
                    ],
                    affected_papers=[signal1["paper_id"], signal2["paper_id"]],
                    severity=0.78,
                )
            )

        return gaps

    def _extract_document_signal(self, document: ProcessedDocument) -> Dict[str, object]:
        lowered = document.original_text.lower()
        positive_hits = sum(marker in lowered for marker in self.POSITIVE_FINDING_MARKERS)
        negative_hits = sum(marker in lowered for marker in self.NEGATIVE_FINDING_MARKERS)

        polarity = "neutral"
        if positive_hits > negative_hits:
            polarity = "positive"
        elif negative_hits > positive_hits:
            polarity = "negative"

        keywords: Set[str] = {
            token.lemma.lower()
            for token in document.tokens
            if token.is_alpha and not token.is_stop and len(token.lemma) > 3
        }

        if not keywords:
            keywords = set(re.findall(r"[a-zA-Z]{4,}", lowered))

        return {
            "paper_id": document.paper_id,
            "polarity": polarity,
            "keywords": keywords,
            "evidence": document.original_text.strip(),
        }

    def _categorize_gap(self, lowered_text: str) -> GapType:
        if any(term in lowered_text for term in ["method", "approach", "design", "sample"]):
            return GapType.METHODOLOGICAL
        if any(term in lowered_text for term in ["theme", "topic", "domain", "underexplored"]):
            return GapType.THEMATIC
        return GapType.EMPIRICAL

    def _find_underexplored_theme_labels(self, topic_results: TopicResults) -> List[str]:
        topic_lookup = {
            topic.id: topic.label
            for topic in topic_results.lda_topics + topic_results.bert_topics
        }
        topic_counts = Counter(
            assignment.primary_topic
            for assignment in topic_results.topic_assignments
            if assignment.primary_topic
        )

        labels = []
        for topic_id, label in topic_lookup.items():
            if topic_counts.get(topic_id, 0) < 3:
                labels.append(label)
        return labels

    def _build_coverage_analysis(
        self,
        topic_results: TopicResults,
        methodology_results: MethodologyResults,
    ) -> Dict[str, float]:
        topic_assignments = [
            assignment.primary_topic
            for assignment in topic_results.topic_assignments
            if assignment.primary_topic
        ]
        topic_counts = Counter(topic_assignments)
        methodology_counts = Counter(
            methodology.study_type.value
            for methodology in methodology_results.methodologies.values()
        )

        coverage: Dict[str, float] = {}
        total_topics = max(len(topic_assignments), 1)
        total_methods = max(sum(methodology_counts.values()), 1)

        for topic_id, count in topic_counts.items():
            coverage[f"topic:{topic_id}"] = count / total_topics

        for method_name, count in methodology_counts.items():
            coverage[f"methodology:{method_name}"] = count / total_methods

        return coverage

    def _deduplicate_gaps(self, gaps: List[ResearchGap]) -> List[ResearchGap]:
        deduped: List[ResearchGap] = []
        seen: Set[Tuple[str, str]] = set()

        for gap in gaps:
            key = (gap.gap_type.value, gap.description)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(gap)

        deduped.sort(key=lambda gap: gap.severity, reverse=True)
        return deduped

    def _split_sentences(self, text: str) -> List[str]:
        sentences = re.split(r"(?<=[.!?])\s+", text.strip())
        return [sentence for sentence in sentences if sentence]
