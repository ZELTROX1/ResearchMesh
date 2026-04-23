"""
Groq-powered literature review synthesis engine.

This module implements the ISynthesisEngine interface using Groq's fast LLM inference
to generate coherent, multi-paragraph literature reviews from analytical results.
"""

import asyncio
import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from groq import Groq

from ..core.config import get_config
from ..core.interfaces import ISynthesisEngine, SynthesisError
from ..core.models import (
    AnalysisResults,
    LiteratureReview,
    ResearchPaper,
    ReviewMetadata,
    ThematicSection,
)


logger = logging.getLogger(__name__)


class GroqSynthesisEngine(ISynthesisEngine):
    """Literature review synthesis engine using Groq API."""
    
    def __init__(self, api_key: Optional[str] = None):
        """Initialize the Groq synthesis engine.
        
        Args:
            api_key: Groq API key. If None, uses config or environment variable.
        """
        self.config = get_config()
        
        # Initialize Groq client
        self.api_key = api_key or self.config.llm.api_key
        if not self.api_key:
            raise SynthesisError("Groq API key not provided. Set LRG_GROQ_API_KEY environment variable.")
        
        self.client = Groq(api_key=self.api_key)
        self.model_name = self.config.llm.model_name
        self.temperature = self.config.llm.temperature
        self.max_tokens = self.config.llm.max_tokens
        self.timeout = self.config.llm.timeout
        
        logger.info(f"Initialized Groq synthesis engine with model: {self.model_name}")
    
    def generate_review(self, analysis_results: AnalysisResults, 
                       papers: List[ResearchPaper]) -> LiteratureReview:
        """Generate coherent literature review from analytical results.
        
        Args:
            analysis_results: Complete analysis results from all pipeline stages.
            papers: Original research papers.
            
        Returns:
            Generated literature review.
            
        Raises:
            SynthesisError: If review generation fails.
        """
        logger.info(f"Starting literature review synthesis for {len(papers)} papers")
        start_time = time.time()
        
        try:
            # Generate each section
            introduction = self.generate_introduction(analysis_results)
            thematic_sections = self.generate_thematic_sections(analysis_results)
            methodology_comparison = self.generate_methodology_comparison(analysis_results)
            research_gaps = self.generate_research_gaps_section(analysis_results)
            conclusion = self.generate_conclusion(analysis_results)
            
            # Create metadata
            processing_time = time.time() - start_time
            metadata = ReviewMetadata(
                generation_time=datetime.now(),
                corpus_size=len(papers),
                processing_time=processing_time,
                model_versions={
                    "groq_model": self.model_name,
                    "synthesis_engine": "GroqSynthesisEngine v1.0"
                }
            )
            
            # Create literature review
            review = LiteratureReview(
                introduction=introduction,
                thematic_sections=thematic_sections,
                methodology_comparison=methodology_comparison,
                research_gaps=research_gaps,
                conclusion=conclusion,
                bibliography=[],  # Will be populated by citation handler
                metadata=metadata
            )
            
            logger.info(f"Literature review synthesis completed in {processing_time:.2f}s: "
                       f"{review.total_word_count} words, {len(thematic_sections)} sections")
            
            return review
            
        except Exception as e:
            raise SynthesisError(f"Literature review generation failed: {e}")
    
    def generate_introduction(self, analysis_results: AnalysisResults) -> str:
        """Generate introduction section.
        
        Args:
            analysis_results: Complete analysis results.
            
        Returns:
            Introduction text.
        """
        logger.info("Generating introduction section")
        
        # Prepare context for introduction
        context = self._build_introduction_context(analysis_results)
        
        prompt = f"""
Write a comprehensive introduction for a literature review based on the following analysis:

CORPUS OVERVIEW:
- Number of papers analyzed: {len(analysis_results.statistical_analysis.keywords)}
- Key research themes identified: {len(analysis_results.topic_analysis.lda_topics + analysis_results.topic_analysis.bert_topics)}
- Research gaps detected: {len(analysis_results.gap_analysis.detected_gaps)}

TOP KEYWORDS:
{self._format_keywords(analysis_results.statistical_analysis.keywords[:10])}

MAIN RESEARCH THEMES:
{self._format_topics(analysis_results.topic_analysis.lda_topics[:5])}

INSTRUCTIONS:
1. Write a scholarly introduction that establishes the research domain
2. Highlight the significance of the research area
3. Provide an overview of the current state of research
4. Outline the structure and scope of this literature review
5. Use formal academic language appropriate for a literature review
6. Aim for 200-400 words
7. Do not include citations (they will be added later)

Introduction:
"""
        
        return self._call_groq_api(prompt, max_tokens=600)
    
    def generate_thematic_sections(self, analysis_results: AnalysisResults) -> List[ThematicSection]:
        """Generate thematic sections based on topics.
        
        Args:
            analysis_results: Complete analysis results.
            
        Returns:
            List of thematic sections.
        """
        logger.info("Generating thematic sections")
        
        sections = []
        
        # Combine LDA and BERT topics
        all_topics = analysis_results.topic_analysis.lda_topics + analysis_results.topic_analysis.bert_topics
        
        # Sort topics by coherence score and take top topics
        sorted_topics = sorted(all_topics, key=lambda t: t.coherence_score, reverse=True)
        top_topics = sorted_topics[:min(6, len(sorted_topics))]  # Limit to 6 sections
        
        for i, topic in enumerate(top_topics):
            section_content = self._generate_thematic_section_content(topic, analysis_results)
            
            section = ThematicSection(
                title=topic.label,
                content=section_content,
                topic_ids=[topic.id],
                cited_papers=topic.representative_papers,
            )
            sections.append(section)
        
        logger.info(f"Generated {len(sections)} thematic sections")
        return sections
    
    def _generate_thematic_section_content(self, topic: Any, analysis_results: AnalysisResults) -> str:
        """Generate content for a single thematic section.
        
        Args:
            topic: Topic object.
            analysis_results: Complete analysis results.
            
        Returns:
            Section content.
        """
        prompt = f"""
Write a comprehensive section for a literature review on the following research theme:

THEME: {topic.label}

KEY TERMS: {', '.join(topic.keywords[:8])}

COHERENCE SCORE: {topic.coherence_score:.3f}

REPRESENTATIVE PAPERS: {len(topic.representative_papers)} papers focus on this theme

RELATED METHODOLOGIES:
{self._get_methodologies_for_topic(topic, analysis_results)}

INSTRUCTIONS:
1. Write a scholarly section that synthesizes research in this thematic area
2. Discuss the main approaches, findings, and contributions
3. Compare and contrast different studies and methodologies
4. Highlight key insights and developments in this area
5. Use formal academic language
6. Aim for 300-500 words
7. Do not include citations (they will be added later)
8. Focus on synthesis rather than just summarization

Section content:
"""
        
        return self._call_groq_api(prompt, max_tokens=800)
    
    def generate_methodology_comparison(self, analysis_results: AnalysisResults) -> str:
        """Generate methodology comparison section.
        
        Args:
            analysis_results: Complete analysis results.
            
        Returns:
            Methodology comparison text.
        """
        logger.info("Generating methodology comparison section")
        
        methodologies = analysis_results.methodology_analysis.methodologies
        conflicts = analysis_results.methodology_analysis.conflicts
        
        prompt = f"""
Write a comprehensive methodology comparison section for a literature review based on the following analysis:

METHODOLOGICAL APPROACHES IDENTIFIED:
{self._format_methodologies(methodologies)}

METHODOLOGICAL CONFLICTS DETECTED:
{len(conflicts)} conflicts identified between different approaches

METHODOLOGY DISTRIBUTION:
{self._get_methodology_distribution(methodologies)}

INSTRUCTIONS:
1. Compare and contrast the different methodological approaches used
2. Discuss the strengths and limitations of each approach
3. Highlight any methodological conflicts or disagreements
4. Analyze trends in methodological choices
5. Discuss implications for research validity and reliability
6. Use formal academic language
7. Aim for 250-400 words
8. Do not include citations (they will be added later)

Methodology Comparison:
"""
        
        return self._call_groq_api(prompt, max_tokens=600)
    
    def generate_research_gaps_section(self, analysis_results: AnalysisResults) -> str:
        """Generate research gaps section.
        
        Args:
            analysis_results: Complete analysis results.
            
        Returns:
            Research gaps text.
        """
        logger.info("Generating research gaps section")
        
        gaps = analysis_results.gap_analysis.detected_gaps
        underexplored_themes = analysis_results.gap_analysis.underexplored_themes
        
        prompt = f"""
Write a comprehensive research gaps section for a literature review based on the following analysis:

IDENTIFIED RESEARCH GAPS:
{self._format_research_gaps(gaps)}

UNDEREXPLORED THEMES:
{', '.join(underexplored_themes[:5]) if underexplored_themes else 'None identified'}

GAP CATEGORIES:
- Methodological gaps: {len([g for g in gaps if g.gap_type.value == 'methodological'])}
- Thematic gaps: {len([g for g in gaps if g.gap_type.value == 'thematic'])}
- Empirical gaps: {len([g for g in gaps if g.gap_type.value == 'empirical'])}

INSTRUCTIONS:
1. Systematically present the identified research gaps
2. Categorize gaps by type (methodological, thematic, empirical)
3. Discuss the significance and implications of each gap
4. Suggest potential directions for future research
5. Prioritize gaps based on their importance and feasibility
6. Use formal academic language
7. Aim for 250-400 words
8. Do not include citations (they will be added later)

Research Gaps:
"""
        
        return self._call_groq_api(prompt, max_tokens=600)
    
    def generate_conclusion(self, analysis_results: AnalysisResults) -> str:
        """Generate conclusion section.
        
        Args:
            analysis_results: Complete analysis results.
            
        Returns:
            Conclusion text.
        """
        logger.info("Generating conclusion section")
        
        prompt = f"""
Write a comprehensive conclusion for a literature review based on the following analysis:

RESEARCH SYNTHESIS SUMMARY:
- Total themes analyzed: {len(analysis_results.topic_analysis.lda_topics + analysis_results.topic_analysis.bert_topics)}
- Methodological approaches: {len({method.study_type.value for method in analysis_results.methodology_analysis.methodologies.values()})}
- Research gaps identified: {len(analysis_results.gap_analysis.detected_gaps)}
- Key research clusters: {len(analysis_results.semantic_analysis.semantic_clusters)}

MAIN FINDINGS:
{self._summarize_main_findings(analysis_results)}

FUTURE DIRECTIONS:
{self._summarize_future_directions(analysis_results)}

INSTRUCTIONS:
1. Synthesize the main findings and contributions from the literature
2. Highlight the current state of knowledge in the field
3. Discuss the implications of the research for theory and practice
4. Outline key areas for future research based on identified gaps
5. Provide a forward-looking perspective on the field
6. Use formal academic language
7. Aim for 200-350 words
8. Do not include citations (they will be added later)

Conclusion:
"""
        
        return self._call_groq_api(prompt, max_tokens=500)
    
    def _call_groq_api(self, prompt: str, max_tokens: Optional[int] = None) -> str:
        """Call Groq API with error handling and retries.
        
        Args:
            prompt: Prompt for the LLM.
            max_tokens: Maximum tokens to generate.
            
        Returns:
            Generated text.
            
        Raises:
            SynthesisError: If API call fails after retries.
        """
        max_tokens = max_tokens or self.max_tokens
        max_retries = self.config.llm.max_retries
        base_delay = self.config.llm.base_delay
        
        for attempt in range(max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=self.model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "You are an expert academic writer specializing in literature reviews. "
                                     "Write clear, coherent, and scholarly text that synthesizes research findings."
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],
                    temperature=self.temperature,
                    max_tokens=max_tokens,
                    timeout=self.timeout
                )
                
                return response.choices[0].message.content.strip()
                
            except Exception as e:
                logger.warning(f"Groq API call attempt {attempt + 1} failed: {e}")
                
                if attempt == max_retries - 1:
                    raise SynthesisError(f"Groq API call failed after {max_retries} attempts: {e}")
                
                # Exponential backoff
                delay = base_delay * (2 ** attempt)
                time.sleep(delay)
    
    def _build_introduction_context(self, analysis_results: AnalysisResults) -> Dict[str, Any]:
        """Build context for introduction generation."""
        return {
            "num_papers": len(analysis_results.statistical_analysis.keywords),
            "top_keywords": analysis_results.statistical_analysis.keywords[:10],
            "main_topics": analysis_results.topic_analysis.lda_topics[:5],
            "research_gaps": len(analysis_results.gap_analysis.detected_gaps),
        }
    
    def _format_keywords(self, keywords: List[Any]) -> str:
        """Format keywords for prompt."""
        return ', '.join([kw.term for kw in keywords])
    
    def _format_topics(self, topics: List[Any]) -> str:
        """Format topics for prompt."""
        return '\n'.join([f"- {topic.label}: {', '.join(topic.keywords[:5])}" for topic in topics])
    
    def _format_methodologies(self, methodologies: Dict[str, Any]) -> str:
        """Format methodologies for prompt."""
        method_types = {}
        for method in methodologies.values():
            study_type = method.study_type.value
            if study_type not in method_types:
                method_types[study_type] = 0
            method_types[study_type] += 1
        
        return '\n'.join([f"- {method_type}: {count} studies" 
                         for method_type, count in method_types.items()])
    
    def _get_methodology_distribution(self, methodologies: Dict[str, Any]) -> str:
        """Get methodology distribution summary."""
        total = len(methodologies)
        if total == 0:
            return "No methodologies identified"
        
        method_counts = {}
        for method in methodologies.values():
            study_type = method.study_type.value
            method_counts[study_type] = method_counts.get(study_type, 0) + 1
        
        distribution = []
        for method_type, count in method_counts.items():
            percentage = (count / total) * 100
            distribution.append(f"{method_type}: {percentage:.1f}%")
        
        return ', '.join(distribution)
    
    def _format_research_gaps(self, gaps: List[Any]) -> str:
        """Format research gaps for prompt."""
        if not gaps:
            return "No specific gaps identified"
        
        formatted_gaps = []
        for gap in gaps[:5]:  # Limit to top 5 gaps
            formatted_gaps.append(f"- {gap.gap_type.value.title()} Gap: {gap.description}")
        
        return '\n'.join(formatted_gaps)
    
    def _get_methodologies_for_topic(self, topic: Any, analysis_results: AnalysisResults) -> str:
        """Get methodologies related to a specific topic."""
        # This is a simplified implementation
        # In a full implementation, you would map papers to methodologies
        methodologies = analysis_results.methodology_analysis.methodologies
        if not methodologies:
            return "Various methodological approaches"
        
        # Get a sample of methodology types
        method_types = set()
        for method in list(methodologies.values())[:3]:
            method_types.add(method.study_type.value)
        
        return ', '.join(method_types) if method_types else "Mixed methodological approaches"
    
    def _summarize_main_findings(self, analysis_results: AnalysisResults) -> str:
        """Summarize main findings from analysis."""
        findings = []
        
        # Topic diversity
        num_topics = len(analysis_results.topic_analysis.lda_topics + analysis_results.topic_analysis.bert_topics)
        findings.append(f"Research spans {num_topics} distinct thematic areas")
        
        # Methodological diversity
        methodologies = analysis_results.methodology_analysis.methodologies
        if methodologies:
            method_types = set(m.study_type.value for m in methodologies.values())
            findings.append(f"Employs {len(method_types)} different methodological approaches")
        
        # Research maturity
        gaps = analysis_results.gap_analysis.detected_gaps
        if gaps:
            findings.append(f"Identifies {len(gaps)} areas requiring further investigation")
        
        return '; '.join(findings)
    
    def _summarize_future_directions(self, analysis_results: AnalysisResults) -> str:
        """Summarize future research directions."""
        directions = []
        
        # Gap-based directions
        gaps = analysis_results.gap_analysis.detected_gaps
        methodological_gaps = [g for g in gaps if g.gap_type.value == 'methodological']
        thematic_gaps = [g for g in gaps if g.gap_type.value == 'thematic']
        
        if methodological_gaps:
            directions.append("Methodological innovation and standardization")
        
        if thematic_gaps:
            directions.append("Exploration of underresearched thematic areas")
        
        # Underexplored themes
        underexplored = analysis_results.gap_analysis.underexplored_themes
        if underexplored:
            directions.append("Investigation of emerging research themes")
        
        return '; '.join(directions) if directions else "Continued research across identified themes"
