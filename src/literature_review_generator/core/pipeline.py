"""
Main processing pipeline for the Literature Review Generator.

This module orchestrates the complete analysis pipeline from document preprocessing
through literature review generation, coordinating all components and managing
the flow of data between processing stages.
"""

import logging
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from .config import get_config
from .errors import LiteratureReviewError, ensure_structured_error
from .interfaces import (
    ICitationHandler,
    IGapDetector,
    IMethodologyExtractor,
    IOutputRenderer,
    IPreprocessor,
    IQualityEvaluator,
    ISemanticAnalyzer,
    IStatisticalAnalyzer,
    ISynthesisEngine,
    ITopicModeler,
)
from .models import (
    AnalysisResults,
    ErrorCategory,
    LiteratureReview,
    ProcessingStatus,
    QualityMetrics,
    ResearchPaper,
    ReviewMetadata,
)


logger = logging.getLogger(__name__)


class LiteratureReviewPipeline:
    """Main pipeline for literature review generation."""
    
    def __init__(
        self,
        preprocessor: IPreprocessor,
        statistical_analyzer: IStatisticalAnalyzer,
        semantic_analyzer: ISemanticAnalyzer,
        topic_modeler: ITopicModeler,
        methodology_extractor: IMethodologyExtractor,
        gap_detector: IGapDetector,
        synthesis_engine: ISynthesisEngine,
        citation_handler: ICitationHandler,
        output_renderer: IOutputRenderer,
        quality_evaluator: Optional[IQualityEvaluator] = None,
    ):
        """Initialize the pipeline with all required components.
        
        Args:
            preprocessor: Document preprocessing component.
            statistical_analyzer: Statistical analysis component.
            semantic_analyzer: Semantic analysis component.
            topic_modeler: Topic modeling component.
            methodology_extractor: Methodology extraction component.
            gap_detector: Gap detection component.
            synthesis_engine: Literature review synthesis component.
            citation_handler: Citation management component.
            output_renderer: Output rendering component.
            quality_evaluator: Optional quality evaluation component.
        """
        self.preprocessor = preprocessor
        self.statistical_analyzer = statistical_analyzer
        self.semantic_analyzer = semantic_analyzer
        self.topic_modeler = topic_modeler
        self.methodology_extractor = methodology_extractor
        self.gap_detector = gap_detector
        self.synthesis_engine = synthesis_engine
        self.citation_handler = citation_handler
        self.output_renderer = output_renderer
        self.quality_evaluator = quality_evaluator
        
        self.config = get_config()
        self._processing_stages = [
            "preprocessing",
            "statistical_analysis",
            "semantic_analysis", 
            "topic_modeling",
            "methodology_extraction",
            "gap_detection",
            "synthesis",
            "citation_handling",
            "output_rendering",
        ]

    @classmethod
    def create_default(
        cls,
        use_llm_if_available: bool = True,
        include_quality_evaluator: bool = True,
    ) -> "LiteratureReviewPipeline":
        """Create a fully wired pipeline using built-in implementations."""
        from ..analysis.gap_detector import GapDetector
        from ..analysis.methodology_extractor import MethodologyExtractor
        from ..analysis.semantic_analyzer import SemanticAnalyzer
        from ..analysis.statistical_analyzer import StatisticalAnalyzer
        from ..analysis.topic_modeler import TopicModeler
        from ..citation.citation_handler import CitationHandler
        from ..evaluation.quality_evaluator import QualityEvaluator
        from ..output.output_renderer import OutputRenderer
        from ..preprocessing.spacy_preprocessor import SpacyPreprocessor
        from ..synthesis.groq_synthesis_engine import GroqSynthesisEngine
        from ..synthesis.template_synthesis_engine import TemplateSynthesisEngine

        synthesis_engine = TemplateSynthesisEngine()
        if use_llm_if_available and get_config().llm.api_key:
            try:
                synthesis_engine = GroqSynthesisEngine()
            except Exception as exc:
                logger.warning(
                    "Falling back to the template synthesis engine because Groq initialization failed: %s",
                    exc,
                )

        quality_evaluator = QualityEvaluator() if include_quality_evaluator else None

        return cls(
            preprocessor=SpacyPreprocessor(),
            statistical_analyzer=StatisticalAnalyzer(),
            semantic_analyzer=SemanticAnalyzer(),
            topic_modeler=TopicModeler(
                min_topics=get_config().topic_modeling.min_topics,
                max_topics=get_config().topic_modeling.max_topics,
            ),
            methodology_extractor=MethodologyExtractor(),
            gap_detector=GapDetector(),
            synthesis_engine=synthesis_engine,
            citation_handler=CitationHandler(),
            output_renderer=OutputRenderer(),
            quality_evaluator=quality_evaluator,
        )
    
    def process_corpus(
        self,
        papers: List[ResearchPaper],
        output_format: str = "markdown",
        status_callback: Optional[callable] = None,
    ) -> Dict[str, Any]:
        """Process a corpus of research papers into a literature review.
        
        Args:
            papers: List of research papers to process.
            output_format: Output format ("markdown" or "json").
            status_callback: Optional callback for progress updates.
            
        Returns:
            Dictionary containing the literature review and metadata.
            
        Raises:
            ValueError: If corpus is invalid or processing fails.
        """
        start_time = time.time()
        
        try:
            # Validate corpus
            self._validate_corpus(papers)
            
            # Process through pipeline stages
            logger.info(f"Starting literature review generation for {len(papers)} papers")
            
            # Stage 1: Preprocessing
            self._update_status("preprocessing", 0.1, status_callback)
            processed_documents = self._run_preprocessing(papers)
            
            # Stage 2: Statistical Analysis
            self._update_status("statistical_analysis", 0.2, status_callback)
            statistical_results = self._run_statistical_analysis(processed_documents)
            
            # Stage 3: Semantic Analysis
            self._update_status("semantic_analysis", 0.3, status_callback)
            semantic_results = self._run_semantic_analysis(processed_documents)
            
            # Stage 4: Topic Modeling
            self._update_status("topic_modeling", 0.5, status_callback)
            topic_results = self._run_topic_modeling(processed_documents, semantic_results.embeddings)
            
            # Stage 5: Methodology Extraction
            self._update_status("methodology_extraction", 0.6, status_callback)
            methodology_results = self._run_methodology_extraction(processed_documents)
            
            # Stage 6: Gap Detection
            self._update_status("gap_detection", 0.7, status_callback)
            gap_results = self._run_gap_detection(processed_documents, topic_results, methodology_results)
            
            # Combine analysis results
            analysis_results = AnalysisResults(
                statistical_analysis=statistical_results,
                semantic_analysis=semantic_results,
                topic_analysis=topic_results,
                methodology_analysis=methodology_results,
                gap_analysis=gap_results,
            )
            
            # Stage 7: Synthesis
            self._update_status("synthesis", 0.8, status_callback)
            literature_review = self._run_synthesis(analysis_results, papers)
            
            # Stage 8: Citation Handling
            self._update_status("citation_handling", 0.9, status_callback)
            literature_review = self._add_citations(literature_review, papers)
            
            # Stage 9: Output Rendering
            self._update_status("output_rendering", 0.95, status_callback)
            rendered_output = self._render_output(literature_review, output_format)
            
            # Quality Evaluation (if available)
            quality_metrics = None
            if self.quality_evaluator:
                quality_metrics = self._evaluate_quality(literature_review, papers)
            
            processing_time = time.time() - start_time
            
            # Final status update
            self._update_status("completed", 1.0, status_callback)
            
            logger.info(f"Literature review generation completed in {processing_time:.2f} seconds")
            
            return {
                "literature_review": literature_review,
                "rendered_output": rendered_output,
                "quality_metrics": quality_metrics,
                "processing_time": processing_time,
                "corpus_size": len(papers),
                "output_format": output_format,
            }
            
        except LiteratureReviewError as exc:
            logger.error("Pipeline processing failed: %s", exc.message, exc_info=True)
            self._update_status(
                "failed",
                0.0,
                status_callback,
                exc.message,
                error_code=exc.error_code,
            )
            raise
        except Exception as exc:
            structured_error = ensure_structured_error(
                exc,
                error_code="PIPELINE_EXECUTION_FAILED",
                category=ErrorCategory.SYSTEM,
                http_status=500,
                stage="pipeline",
            )
            logger.error("Pipeline processing failed: %s", structured_error.message, exc_info=True)
            self._update_status(
                "failed",
                0.0,
                status_callback,
                structured_error.message,
                error_code=structured_error.error_code,
            )
            raise structured_error from exc
    
    def _validate_corpus(self, papers: List[ResearchPaper]) -> None:
        """Validate the input corpus.
        
        Args:
            papers: List of research papers to validate.
            
        Raises:
            ValueError: If corpus is invalid.
        """
        if not papers:
            raise LiteratureReviewError(
                "Corpus cannot be empty",
                error_code="EMPTY_CORPUS",
                category=ErrorCategory.INPUT,
                http_status=400,
                stage="validation",
            )

        if len(papers) < 3:
            raise LiteratureReviewError(
                "At least 3 papers are required to generate a literature review",
                error_code="INSUFFICIENT_CORPUS_SIZE",
                category=ErrorCategory.INPUT,
                http_status=400,
                stage="validation",
                details={"paper_count": len(papers), "minimum_required": 3},
            )
        
        if len(papers) > self.config.api.max_corpus_size:
            raise LiteratureReviewError(
                f"Corpus size {len(papers)} exceeds maximum {self.config.api.max_corpus_size}",
                error_code="CORPUS_LIMIT_EXCEEDED",
                category=ErrorCategory.INPUT,
                http_status=400,
                stage="validation",
                details={
                    "paper_count": len(papers),
                    "maximum_allowed": self.config.api.max_corpus_size,
                },
            )
        
        # Validate individual papers
        for i, paper in enumerate(papers):
            try:
                # Paper validation is handled in ResearchPaper.__post_init__
                if not self.preprocessor.validate_language(paper.abstract):
                    logger.warning(f"Paper {i+1} may not be in English: {paper.title}")
            except Exception as exc:
                raise LiteratureReviewError(
                    f"Invalid paper at index {i}: {exc}",
                    error_code="INVALID_PAPER_METADATA",
                    category=ErrorCategory.INPUT,
                    http_status=400,
                    stage="validation",
                    details={"paper_index": i, "paper_id": paper.id},
                    original_error=exc,
                ) from exc
        
        logger.info(f"Corpus validation passed for {len(papers)} papers")
    
    def _run_preprocessing(self, papers: List[ResearchPaper]) -> List[Any]:
        """Run document preprocessing stage.
        
        Args:
            papers: List of research papers.
            
        Returns:
            List of processed documents.
        """
        logger.info("Starting document preprocessing")
        start_time = time.time()
        
        processed_documents = self.preprocessor.process_corpus(papers)
        
        processing_time = time.time() - start_time
        logger.info(f"Preprocessing completed in {processing_time:.2f}s, "
                   f"processed {len(processed_documents)}/{len(papers)} documents")
        
        if len(processed_documents) < 3:
            raise LiteratureReviewError(
                f"Insufficient documents after preprocessing: {len(processed_documents)} < 3",
                error_code="INSUFFICIENT_PROCESSED_DOCUMENTS",
                category=ErrorCategory.PROCESSING,
                http_status=400,
                stage="preprocessing",
                details={
                    "processed_documents": len(processed_documents),
                    "minimum_required": 3,
                    "submitted_papers": len(papers),
                },
            )
        
        return processed_documents
    
    def _run_statistical_analysis(self, documents: List[Any]) -> Any:
        """Run statistical analysis stage.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            Statistical analysis results.
        """
        logger.info("Starting statistical analysis")
        start_time = time.time()
        
        results = self.statistical_analyzer.analyze(documents)
        
        processing_time = time.time() - start_time
        logger.info(f"Statistical analysis completed in {processing_time:.2f}s, "
                   f"extracted {len(results.keywords)} keywords, "
                   f"found {len(results.document_clusters)} clusters")
        
        return results
    
    def _run_semantic_analysis(self, documents: List[Any]) -> Any:
        """Run semantic analysis stage.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            Semantic analysis results.
        """
        logger.info("Starting semantic analysis")
        start_time = time.time()
        
        results = self.semantic_analyzer.analyze(documents)
        
        processing_time = time.time() - start_time
        logger.info(f"Semantic analysis completed in {processing_time:.2f}s, "
                   f"generated {len(results.embeddings)} embeddings, "
                   f"found {len(results.semantic_clusters)} semantic clusters")
        
        return results
    
    def _run_topic_modeling(self, documents: List[Any], embeddings: List[Any]) -> Any:
        """Run topic modeling stage.
        
        Args:
            documents: List of processed documents.
            embeddings: Document embeddings.
            
        Returns:
            Topic modeling results.
        """
        logger.info("Starting topic modeling")
        start_time = time.time()
        
        results = self.topic_modeler.analyze(documents, embeddings)
        
        processing_time = time.time() - start_time
        total_topics = len(results.lda_topics) + len(results.bert_topics)
        logger.info(f"Topic modeling completed in {processing_time:.2f}s, "
                   f"discovered {total_topics} topics "
                   f"({len(results.lda_topics)} LDA, {len(results.bert_topics)} BERT)")
        
        return results
    
    def _run_methodology_extraction(self, documents: List[Any]) -> Any:
        """Run methodology extraction stage.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            Methodology analysis results.
        """
        logger.info("Starting methodology extraction")
        start_time = time.time()
        
        results = self.methodology_extractor.analyze(documents)
        
        processing_time = time.time() - start_time
        logger.info(f"Methodology extraction completed in {processing_time:.2f}s, "
                   f"extracted {len(results.methodologies)} methodologies, "
                   f"found {len(results.conflicts)} conflicts")
        
        return results
    
    def _run_gap_detection(self, documents: List[Any], topic_results: Any, 
                          methodology_results: Any) -> Any:
        """Run gap detection stage.
        
        Args:
            documents: List of processed documents.
            topic_results: Topic modeling results.
            methodology_results: Methodology analysis results.
            
        Returns:
            Gap detection results.
        """
        logger.info("Starting gap detection")
        start_time = time.time()
        
        results = self.gap_detector.analyze(documents, topic_results, methodology_results)
        
        processing_time = time.time() - start_time
        logger.info(f"Gap detection completed in {processing_time:.2f}s, "
                   f"identified {len(results.detected_gaps)} research gaps, "
                   f"{len(results.underexplored_themes)} underexplored themes")
        
        return results
    
    def _run_synthesis(self, analysis_results: AnalysisResults, 
                      papers: List[ResearchPaper]) -> LiteratureReview:
        """Run literature review synthesis stage.
        
        Args:
            analysis_results: Complete analysis results.
            papers: Original research papers.
            
        Returns:
            Generated literature review.
        """
        logger.info("Starting literature review synthesis")
        start_time = time.time()
        
        literature_review = self.synthesis_engine.generate_review(analysis_results, papers)
        
        processing_time = time.time() - start_time
        logger.info(f"Synthesis completed in {processing_time:.2f}s, "
                   f"generated {literature_review.total_word_count} words, "
                   f"{len(literature_review.thematic_sections)} sections")
        
        return literature_review
    
    def _add_citations(self, review: LiteratureReview, 
                      papers: List[ResearchPaper]) -> LiteratureReview:
        """Add citations to the literature review.
        
        Args:
            review: Literature review to add citations to.
            papers: Original research papers.
            
        Returns:
            Literature review with citations added.
        """
        logger.info("Adding citations to literature review")
        start_time = time.time()
        
        # Create citation index
        citation_index = self.citation_handler.create_citation_index(papers)
        
        # Update bibliography
        review.bibliography = list(citation_index.values())
        
        processing_time = time.time() - start_time
        logger.info(f"Citation handling completed in {processing_time:.2f}s, "
                   f"added {len(review.bibliography)} citations")
        
        return review
    
    def _render_output(self, review: LiteratureReview, output_format: str) -> Any:
        """Render the literature review in the specified format.
        
        Args:
            review: Literature review to render.
            output_format: Output format ("markdown" or "json").
            
        Returns:
            Rendered output in the specified format.
        """
        logger.info(f"Rendering output in {output_format} format")
        start_time = time.time()
        
        if output_format == "markdown":
            rendered = self.output_renderer.render_markdown(review)
        elif output_format == "json":
            rendered = self.output_renderer.render_json(review)
        else:
            raise LiteratureReviewError(
                f"Unsupported output format: {output_format}",
                error_code="UNSUPPORTED_OUTPUT_FORMAT",
                category=ErrorCategory.INPUT,
                http_status=400,
                stage="output_rendering",
                details={"output_format": output_format},
            )
        
        processing_time = time.time() - start_time
        logger.info(f"Output rendering completed in {processing_time:.2f}s")
        
        return rendered
    
    def _evaluate_quality(self, review: LiteratureReview, 
                         papers: List[ResearchPaper]) -> QualityMetrics:
        """Evaluate the quality of the generated review.
        
        Args:
            review: Generated literature review.
            papers: Original research papers.
            
        Returns:
            Quality metrics.
        """
        logger.info("Evaluating literature review quality")
        start_time = time.time()
        
        generated_text = self.output_renderer.render_markdown(review)
        reference_texts = [paper.abstract for paper in papers]

        rouge_scores = self.quality_evaluator.compute_rouge_scores(
            generated_text,
            reference_texts,
        )
        bert_score = self.quality_evaluator.compute_bert_score(
            generated_text,
            reference_texts,
        )
        citation_coverage = self.quality_evaluator.evaluate_citation_coverage(review)
        coherence_score = self.quality_evaluator.evaluate_coherence(review)
        
        # Create quality metrics object
        quality_metrics = QualityMetrics(
            rouge_scores=rouge_scores,
            bert_score=bert_score,
            citation_coverage=citation_coverage,
            coherence_score=coherence_score,
            word_count=review.total_word_count,
        )
        review.metadata.quality_metrics = {
            **rouge_scores,
            "bert_score": bert_score,
            "citation_coverage": citation_coverage,
            "coherence_score": coherence_score,
        }
        
        processing_time = time.time() - start_time
        logger.info(f"Quality evaluation completed in {processing_time:.2f}s, "
                   f"coverage: {citation_coverage:.2%}, coherence: {coherence_score:.3f}, "
                   f"bert_score: {bert_score:.3f}")
        
        # Check quality thresholds
        if citation_coverage < self.config.quality.min_citation_coverage:
            logger.warning(f"Citation coverage {citation_coverage:.2%} below threshold "
                          f"{self.config.quality.min_citation_coverage:.2%}")
        
        if coherence_score < self.config.quality.min_coherence_score:
            logger.warning(f"Coherence score {coherence_score:.3f} below threshold "
                          f"{self.config.quality.min_coherence_score:.3f}")
        
        return quality_metrics
    
    def _update_status(
        self,
        stage: str,
        progress: float,
        callback: Optional[callable],
        error: Optional[str] = None,
        error_code: Optional[str] = None,
    ) -> None:
        """Update processing status.
        
        Args:
            stage: Current processing stage.
            progress: Progress percentage (0.0 to 1.0).
            callback: Optional status callback function.
            error: Optional error message.
        """
        if callback:
            status = ProcessingStatus(
                job_id="",  # Will be set by caller
                status="failed" if error else ("completed" if progress >= 1.0 else "processing"),
                progress=progress,
                current_stage=stage,
                error_message=error,
                error_code=error_code,
            )
            callback(status)
    
    def get_processing_stages(self) -> List[str]:
        """Get list of processing stages.
        
        Returns:
            List of processing stage names.
        """
        return self._processing_stages.copy()
    
    def estimate_processing_time(self, corpus_size: int) -> float:
        """Estimate processing time based on corpus size.
        
        Args:
            corpus_size: Number of papers in corpus.
            
        Returns:
            Estimated processing time in seconds.
        """
        # Base time estimates per stage (in seconds)
        base_times = {
            "preprocessing": 0.5,
            "statistical_analysis": 0.3,
            "semantic_analysis": 1.0,
            "topic_modeling": 2.0,
            "methodology_extraction": 0.5,
            "gap_detection": 0.3,
            "synthesis": 3.0,
            "citation_handling": 0.2,
            "output_rendering": 0.1,
        }
        
        # Scale factor based on corpus size
        scale_factor = max(1.0, corpus_size / 10.0)
        
        # Calculate total estimated time
        total_time = sum(base_times.values()) * scale_factor
        
        # Add buffer for overhead
        return total_time * 1.2
