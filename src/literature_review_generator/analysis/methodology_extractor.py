"""
Rule-based methodology extraction and comparison.

This module extracts lightweight methodology metadata directly from processed
abstracts so the main pipeline can compare research approaches without relying
on an unavailable external service.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np

from ..core.interfaces import IMethodologyExtractor, MethodologyExtractionError
from ..core.models import Methodology, MethodologyResults, ProcessedDocument, StudyType


logger = logging.getLogger(__name__)


class MethodologyExtractor(IMethodologyExtractor):
    """Extract methodology details with keyword and regex heuristics."""

    STUDY_TYPE_PATTERNS: Dict[StudyType, List[str]] = {
        StudyType.EXPERIMENTAL: [
            "experiment",
            "experimental",
            "trial",
            "randomized",
            "control group",
            "intervention",
            "evaluated",
        ],
        StudyType.OBSERVATIONAL: [
            "observational",
            "survey",
            "cohort",
            "cross-sectional",
            "longitudinal",
            "case study",
            "interview",
            "retrospective",
        ],
        StudyType.COMPUTATIONAL: [
            "algorithm",
            "model",
            "simulation",
            "dataset",
            "benchmark",
            "neural network",
            "machine learning",
            "computational",
            "framework",
        ],
        StudyType.THEORETICAL: [
            "theoretical",
            "proof",
            "formal analysis",
            "conceptual",
            "proposition",
            "taxonomy",
        ],
    }

    APPROACH_PATTERNS: Dict[str, List[str]] = {
        "regression analysis": ["regression", "logistic regression", "linear regression"],
        "classification": ["classification", "classifier", "predict", "prediction"],
        "clustering": ["clustering", "cluster analysis"],
        "simulation": ["simulation", "simulated"],
        "survey analysis": ["survey", "questionnaire"],
        "qualitative analysis": ["thematic analysis", "qualitative", "interview"],
        "benchmark evaluation": ["benchmark", "evaluation", "ablation"],
        "comparative analysis": ["compare", "comparison", "contrast"],
    }

    SAMPLE_SIZE_PATTERNS = [
        re.compile(r"\bn\s*=\s*(\d{1,6})\b", re.IGNORECASE),
        re.compile(r"\bsample of\s+(\d{1,6})\b", re.IGNORECASE),
        re.compile(r"\b(\d{1,6})\s+(?:participants|subjects|patients|samples|documents|instances)\b", re.IGNORECASE),
    ]

    def extract_methodology(self, document: ProcessedDocument) -> Optional[Methodology]:
        """Extract methodology metadata from a single document."""
        text = document.original_text.strip()
        lowered = text.lower()

        study_type = self._classify_study_type(lowered)
        sample_size = self._extract_sample_size(lowered)
        analytical_approach = self._extract_analytical_approach(lowered)
        key_components = self._extract_key_components(lowered)

        if study_type is None and sample_size is None and not analytical_approach and not key_components:
            return None

        if study_type is None:
            study_type = StudyType.COMPUTATIONAL if analytical_approach else StudyType.THEORETICAL

        return Methodology(
            study_type=study_type,
            sample_size=sample_size,
            analytical_approach=analytical_approach,
            key_components=key_components,
        )

    def _classify_study_type(self, lowered_text: str) -> Optional[StudyType]:
        scores = {}
        for study_type, patterns in self.STUDY_TYPE_PATTERNS.items():
            scores[study_type] = sum(1 for pattern in patterns if pattern in lowered_text)

        best_type, best_score = max(scores.items(), key=lambda item: item[1])
        return best_type if best_score > 0 else None

    def _extract_sample_size(self, lowered_text: str) -> Optional[int]:
        for pattern in self.SAMPLE_SIZE_PATTERNS:
            match = pattern.search(lowered_text)
            if match:
                return int(match.group(1))
        return None

    def _extract_analytical_approach(self, lowered_text: str) -> str:
        matches = [
            label
            for label, patterns in self.APPROACH_PATTERNS.items()
            if any(pattern in lowered_text for pattern in patterns)
        ]
        return ", ".join(matches[:3])

    def _extract_key_components(self, lowered_text: str) -> List[str]:
        components: List[str] = []

        for study_type, patterns in self.STUDY_TYPE_PATTERNS.items():
            components.extend(pattern for pattern in patterns if pattern in lowered_text)

        for label, patterns in self.APPROACH_PATTERNS.items():
            if any(pattern in lowered_text for pattern in patterns):
                components.append(label)

        deduped = []
        for component in components:
            if component not in deduped:
                deduped.append(component)

        return deduped[:8]

    def compare_methodologies(self, method1: Methodology, method2: Methodology) -> float:
        """Calculate methodology similarity between two extracted methods."""
        study_type_score = 1.0 if method1.study_type == method2.study_type else 0.0

        components1 = set(method1.key_components)
        components2 = set(method2.key_components)
        component_union = components1 | components2
        component_score = (
            len(components1 & components2) / len(component_union)
            if component_union
            else 0.0
        )

        approach_score = 0.0
        if method1.analytical_approach and method2.analytical_approach:
            approaches1 = {part.strip() for part in method1.analytical_approach.split(",")}
            approaches2 = {part.strip() for part in method2.analytical_approach.split(",")}
            approach_score = len(approaches1 & approaches2) / len(approaches1 | approaches2)

        sample_score = 0.0
        if method1.sample_size and method2.sample_size:
            larger = max(method1.sample_size, method2.sample_size)
            smaller = min(method1.sample_size, method2.sample_size)
            sample_score = smaller / larger if larger else 0.0

        similarity = (
            0.45 * study_type_score
            + 0.30 * component_score
            + 0.15 * approach_score
            + 0.10 * sample_score
        )
        return float(min(1.0, max(0.0, similarity)))

    def detect_conflicts(self, methodologies: Dict[str, Methodology]) -> List[Tuple[str, str, str]]:
        """Detect likely conflicts between methodologies."""
        conflicts: List[Tuple[str, str, str]] = []

        for (paper1_id, method1), (paper2_id, method2) in combinations(methodologies.items(), 2):
            shared_components = set(method1.key_components) & set(method2.key_components)
            similarity = self.compare_methodologies(method1, method2)

            study_type_conflict = method1.study_type != method2.study_type
            sample_size_conflict = (
                method1.sample_size is not None
                and method2.sample_size is not None
                and max(method1.sample_size, method2.sample_size)
                >= 3 * max(1, min(method1.sample_size, method2.sample_size))
            )

            if shared_components and (study_type_conflict or sample_size_conflict) and similarity < 0.75:
                description = (
                    f"Conflicting methodology signals around {', '.join(sorted(shared_components)[:3])}: "
                    f"{method1.study_type.value} vs {method2.study_type.value}"
                )
                conflicts.append((paper1_id, paper2_id, description))

        return conflicts

    def build_comparison_rows(self, methodologies: Dict[str, Methodology]) -> List[Dict[str, object]]:
        """Create comparison rows suitable for tabular rendering."""
        rows = []
        for paper_id, methodology in methodologies.items():
            rows.append(
                {
                    "paper_id": paper_id,
                    "study_type": methodology.study_type.value,
                    "sample_size": methodology.sample_size,
                    "analytical_approach": methodology.analytical_approach,
                    "key_components": methodology.key_components,
                }
            )
        return rows

    def analyze(self, documents: List[ProcessedDocument]) -> MethodologyResults:
        """Perform methodology extraction, similarity scoring, and conflict detection."""
        try:
            methodologies: Dict[str, Methodology] = {}
            ordered_ids: List[str] = []

            for document in documents:
                methodology = self.extract_methodology(document)
                if methodology is None:
                    logger.warning("No methodology identified for paper %s", document.paper_id)
                    continue

                if (
                    methodology.sample_size is None
                    and not methodology.analytical_approach
                    and not methodology.key_components
                ):
                    logger.warning("Skipping empty methodology for paper %s", document.paper_id)
                    continue

                methodologies[document.paper_id] = methodology
                ordered_ids.append(document.paper_id)

            size = len(ordered_ids)
            similarity_matrix = np.eye(size, dtype=float)
            similar_pairs = []

            for i, j in combinations(range(size), 2):
                method1 = methodologies[ordered_ids[i]]
                method2 = methodologies[ordered_ids[j]]
                similarity = self.compare_methodologies(method1, method2)
                similarity_matrix[i, j] = similarity
                similarity_matrix[j, i] = similarity
                if similarity >= 0.75:
                    similar_pairs.append((ordered_ids[i], ordered_ids[j], similarity))

            for paper1_id, paper2_id, similarity in similar_pairs:
                logger.info(
                    "Methodologically similar papers detected: %s and %s (%.2f)",
                    paper1_id,
                    paper2_id,
                    similarity,
                )

            conflicts = self.detect_conflicts(methodologies)

            return MethodologyResults(
                methodologies=methodologies,
                similarity_matrix=similarity_matrix,
                conflicts=conflicts,
            )

        except Exception as exc:
            raise MethodologyExtractionError(f"Methodology analysis failed: {exc}") from exc

    def summarize_distribution(self, methodologies: Dict[str, Methodology]) -> Dict[str, int]:
        """Summarize methodology counts by study type."""
        distribution = Counter(method.study_type.value for method in methodologies.values())
        return dict(distribution)
