"""
Deterministic template-based synthesis engine.

This fallback engine keeps the pipeline usable when an external LLM is not
available. It produces structured, citation-ready prose from the intermediate
analysis outputs.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import List

from ..core.interfaces import ISynthesisEngine
from ..core.models import AnalysisResults, LiteratureReview, ResearchPaper, ReviewMetadata, ThematicSection


logger = logging.getLogger(__name__)


class TemplateSynthesisEngine(ISynthesisEngine):
    """Generate a structured literature review from analysis results locally."""

    def generate_review(
        self,
        analysis_results: AnalysisResults,
        papers: List[ResearchPaper],
    ) -> LiteratureReview:
        introduction = self.generate_introduction(analysis_results)
        thematic_sections = self.generate_thematic_sections(analysis_results)
        methodology_comparison = self.generate_methodology_comparison(analysis_results)
        research_gaps = self.generate_research_gaps_section(analysis_results)
        conclusion = self.generate_conclusion(analysis_results)

        metadata = ReviewMetadata(
            generation_time=datetime.now(),
            corpus_size=len(papers),
            processing_time=0.0,
            model_versions={"synthesis_engine": "TemplateSynthesisEngine v1.0"},
        )

        return LiteratureReview(
            introduction=introduction,
            thematic_sections=thematic_sections,
            methodology_comparison=methodology_comparison,
            research_gaps=research_gaps,
            conclusion=conclusion,
            bibliography=[],
            metadata=metadata,
        )

    def generate_introduction(self, analysis_results: AnalysisResults) -> str:
        keywords = ", ".join(keyword.term for keyword in analysis_results.statistical_analysis.keywords[:8])
        topics = analysis_results.topic_analysis.lda_topics + analysis_results.topic_analysis.bert_topics
        topic_labels = ", ".join(topic.label for topic in topics[:4]) or "the submitted research themes"
        return (
            "This literature review synthesizes the submitted corpus through complementary "
            f"statistical, semantic, and thematic analyses. Across the dataset, recurring terms such as {keywords} "
            f"indicate that the field is organized around {topic_labels}. The reviewed studies show both shared "
            "research priorities and meaningful variation in methodological choices, motivating a synthesis that "
            "highlights convergence, disagreement, and open questions."
        )

    def generate_thematic_sections(self, analysis_results: AnalysisResults) -> List[ThematicSection]:
        topics = analysis_results.topic_analysis.lda_topics + analysis_results.topic_analysis.bert_topics
        sections: List[ThematicSection] = []

        for topic in topics[:4]:
            keyword_text = ", ".join(topic.keywords[:5])
            methods = self._methodologies_for_papers(
                analysis_results,
                topic.representative_papers,
            )
            method_summary = ", ".join(methods[:3]) if methods else "a mixed set of methodological approaches"
            sections.append(
                ThematicSection(
                    title=topic.label,
                    content=(
                        f"The literature clustered around {topic.label} emphasizes {keyword_text}. "
                        f"Within this theme, the corpus relies on {method_summary}, suggesting that researchers "
                        "approach the topic from related but not identical analytical perspectives. "
                        "Taken together, these papers indicate a maturing line of inquiry, yet the distribution "
                        "of evidence still leaves room for broader validation and more explicit cross-study comparison."
                    ),
                    topic_ids=[topic.id],
                    cited_papers=topic.representative_papers,
                )
            )

        return sections

    def generate_methodology_comparison(self, analysis_results: AnalysisResults) -> str:
        methodologies = analysis_results.methodology_analysis.methodologies
        if not methodologies:
            return "The available abstracts provide limited direct methodological detail, which itself constrains cross-study comparison."

        study_type_counts = {}
        for methodology in methodologies.values():
            key = methodology.study_type.value
            study_type_counts[key] = study_type_counts.get(key, 0) + 1

        conflicts = analysis_results.methodology_analysis.conflicts
        distribution = ", ".join(
            f"{study_type} ({count})" for study_type, count in sorted(study_type_counts.items())
        )

        if conflicts:
            conflict_text = " ".join(conflict[2] for conflict in conflicts[:2])
        else:
            conflict_text = "No major direct methodological conflicts were detected, although coverage remains uneven."

        return (
            f"Methodological extraction shows a corpus shaped by {distribution}. "
            "This spread indicates that the field does not rely on a single dominant design, but instead combines "
            "complementary empirical and computational strategies. "
            f"{conflict_text}"
        )

    def generate_research_gaps_section(self, analysis_results: AnalysisResults) -> str:
        gaps = analysis_results.gap_analysis.detected_gaps
        if not gaps:
            return "No explicit research gaps were detected, although additional corpus coverage would strengthen that conclusion."

        top_gaps = gaps[:4]
        gap_sentences = [
            f"{gap.gap_type.value.title()} gap: {gap.description}"
            for gap in top_gaps
        ]
        return " ".join(gap_sentences)

    def generate_conclusion(self, analysis_results: AnalysisResults) -> str:
        topics = analysis_results.topic_analysis.lda_topics + analysis_results.topic_analysis.bert_topics
        topic_count = len(topics)
        gap_count = len(analysis_results.gap_analysis.detected_gaps)
        cluster_count = len(analysis_results.semantic_analysis.semantic_clusters)
        return (
            f"In summary, the corpus resolves into {topic_count} major themes and {cluster_count} semantic clusters, "
            f"while also surfacing {gap_count} concrete gaps that deserve follow-up work. "
            "The literature therefore appears substantive but uneven: there is enough agreement to outline a coherent "
            "research landscape, yet not enough breadth to claim that the landscape is fully explored."
        )

    def _methodologies_for_papers(
        self,
        analysis_results: AnalysisResults,
        paper_ids: List[str],
    ) -> List[str]:
        labels = []
        methodologies = analysis_results.methodology_analysis.methodologies
        for paper_id in paper_ids:
            methodology = methodologies.get(paper_id)
            if methodology is None:
                continue
            label = methodology.analytical_approach or methodology.study_type.value
            if label not in labels:
                labels.append(label)
        return labels
