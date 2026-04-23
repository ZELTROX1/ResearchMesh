"""
spaCy-based document preprocessing implementation.

This module implements the IPreprocessor interface using spaCy for comprehensive
linguistic analysis including tokenization, POS tagging, dependency parsing,
and named entity recognition.
"""

import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Optional

import spacy
from spacy.lang.en import English
from spacy.tokens import Doc

from ..core.config import get_config
from ..core.interfaces import IPreprocessor, PreprocessingError
from ..core.models import (
    DependencyTree,
    NamedEntity,
    ProcessedDocument,
    ResearchPaper,
    Sentence,
    Token,
)


logger = logging.getLogger(__name__)


class SpacyPreprocessor(IPreprocessor):
    """spaCy-based document preprocessor."""
    
    def __init__(self, model_name: Optional[str] = None, enable_parallel: bool = True):
        """Initialize the spaCy preprocessor.
        
        Args:
            model_name: spaCy model name. If None, uses config default.
            enable_parallel: Whether to enable parallel processing.
        """
        self.config = get_config()
        self.model_name = model_name or self.config.models.spacy_model
        self.enable_parallel = enable_parallel and self.config.performance.enable_parallel_processing
        self.max_workers = self.config.performance.max_workers
        
        # Load spaCy model
        self._load_model()
        
        # Language detector for validation
        self._setup_language_detector()
    
    def _load_model(self) -> None:
        """Load the spaCy model."""
        try:
            logger.info(f"Loading spaCy model: {self.model_name}")
            self.nlp = spacy.load(self.model_name)
            
            # Configure pipeline components
            if "ner" not in self.nlp.pipe_names:
                logger.warning("NER component not found in spaCy model")
            
            if "parser" not in self.nlp.pipe_names:
                logger.warning("Dependency parser not found in spaCy model")
            
            # Set processing limits
            self.nlp.max_length = self.config.models.max_sequence_length * 10  # Allow longer texts
            
            logger.info(f"spaCy model loaded successfully with components: {self.nlp.pipe_names}")
            
        except OSError as e:
            logger.warning(
                "Failed to load spaCy model '%s': %s. Falling back to a blank English pipeline.",
                self.model_name,
                e,
            )
            self.nlp = spacy.blank("en")
            if "sentencizer" not in self.nlp.pipe_names:
                self.nlp.add_pipe("sentencizer")
            self.nlp.max_length = self.config.models.max_sequence_length * 10
    
    def _setup_language_detector(self) -> None:
        """Setup language detection for English validation."""
        try:
            # Use spaCy's built-in language detection if available
            self.lang_detector = English()
            logger.info("Language detector initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize language detector: {e}")
            self.lang_detector = None
    
    def validate_language(self, text: str) -> bool:
        """Validate that text is in English.
        
        Args:
            text: Text to validate.
            
        Returns:
            True if text is in English, False otherwise.
        """
        if not text.strip():
            return False
        
        # Simple heuristic: check for common English words and patterns
        english_indicators = [
            'the', 'and', 'or', 'in', 'on', 'at', 'to', 'for', 'of', 'with',
            'this', 'that', 'these', 'those', 'is', 'are', 'was', 'were',
            'research', 'study', 'analysis', 'method', 'results', 'conclusion'
        ]
        
        text_lower = text.lower()
        english_word_count = sum(1 for word in english_indicators if word in text_lower)
        
        # If we find several English indicators, assume it's English
        if english_word_count >= 3:
            return True
        
        # Additional check: ratio of ASCII characters
        ascii_chars = sum(1 for char in text if ord(char) < 128)
        ascii_ratio = ascii_chars / len(text) if text else 0
        
        # English text should have high ASCII ratio
        return ascii_ratio > 0.9
    
    def process_corpus(self, papers: List[ResearchPaper]) -> List[ProcessedDocument]:
        """Process raw abstracts through linguistic analysis pipeline.
        
        Args:
            papers: List of research papers to process.
            
        Returns:
            List of processed documents with linguistic annotations.
            
        Raises:
            PreprocessingError: If processing fails for critical reasons.
        """
        logger.info(f"Starting preprocessing of {len(papers)} papers")
        start_time = time.time()
        
        processed_documents = []
        failed_papers = []
        
        if self.enable_parallel and len(papers) > 5:
            # Parallel processing for larger corpora
            processed_documents, failed_papers = self._process_parallel(papers)
        else:
            # Sequential processing for smaller corpora
            processed_documents, failed_papers = self._process_sequential(papers)
        
        processing_time = time.time() - start_time
        
        # Log results
        success_count = len(processed_documents)
        failure_count = len(failed_papers)
        
        logger.info(f"Preprocessing completed in {processing_time:.2f}s: "
                   f"{success_count} successful, {failure_count} failed")
        
        if failed_papers:
            logger.warning(f"Failed to process {failure_count} papers: "
                          f"{[p.id for p in failed_papers]}")
        
        # Validate minimum corpus size
        if success_count < 3:
            raise PreprocessingError(
                f"Insufficient papers processed successfully: {success_count} < 3. "
                f"Failed papers: {failure_count}"
            )
        
        return processed_documents
    
    def _process_sequential(self, papers: List[ResearchPaper]) -> tuple[List[ProcessedDocument], List[ResearchPaper]]:
        """Process papers sequentially.
        
        Args:
            papers: List of research papers.
            
        Returns:
            Tuple of (successful_documents, failed_papers).
        """
        processed_documents = []
        failed_papers = []
        
        for paper in papers:
            try:
                processed_doc = self.process_single_document(paper)
                processed_documents.append(processed_doc)
            except Exception as e:
                logger.error(f"Failed to process paper {paper.id}: {e}")
                failed_papers.append(paper)
        
        return processed_documents, failed_papers
    
    def _process_parallel(self, papers: List[ResearchPaper]) -> tuple[List[ProcessedDocument], List[ResearchPaper]]:
        """Process papers in parallel.
        
        Args:
            papers: List of research papers.
            
        Returns:
            Tuple of (successful_documents, failed_papers).
        """
        processed_documents = []
        failed_papers = []
        
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            # Submit processing tasks
            future_to_paper = {
                executor.submit(self._process_paper_safe, paper): paper
                for paper in papers
            }
            
            # Collect results
            for future in as_completed(future_to_paper):
                paper = future_to_paper[future]
                try:
                    result = future.result()
                    if result is not None:
                        processed_documents.append(result)
                    else:
                        failed_papers.append(paper)
                except Exception as e:
                    logger.error(f"Parallel processing failed for paper {paper.id}: {e}")
                    failed_papers.append(paper)
        
        return processed_documents, failed_papers
    
    def _process_paper_safe(self, paper: ResearchPaper) -> Optional[ProcessedDocument]:
        """Safely process a single paper (for parallel execution).
        
        Args:
            paper: Research paper to process.
            
        Returns:
            Processed document or None if processing failed.
        """
        try:
            return self.process_single_document(paper)
        except Exception:
            return None
    
    def process_single_document(self, paper: ResearchPaper) -> ProcessedDocument:
        """Process a single document.
        
        Args:
            paper: Research paper to process.
            
        Returns:
            Processed document with linguistic annotations.
            
        Raises:
            PreprocessingError: If processing fails.
        """
        start_time = time.time()
        
        try:
            # Validate abstract length
            word_count = len(paper.abstract.split())
            if word_count < 50:
                logger.warning(
                    "Abstract too short for paper %s: %s words",
                    paper.id,
                    word_count,
                )
            
            # Validate language
            if not self.validate_language(paper.abstract):
                logger.warning(f"Paper {paper.id} may not be in English")
            
            # Process with spaCy
            doc = self.nlp(paper.abstract)
            
            # Extract linguistic features
            tokens = self._extract_tokens(doc)
            sentences = self._extract_sentences(doc)
            entities = self._extract_entities(doc)
            dependency_tree = self._extract_dependency_tree(doc)
            
            processing_time = time.time() - start_time
            
            processed_doc = ProcessedDocument(
                paper_id=paper.id,
                tokens=tokens,
                sentences=sentences,
                entities=entities,
                dependency_tree=dependency_tree,
                original_text=paper.abstract,
                processing_time=processing_time,
            )
            
            logger.debug(f"Processed paper {paper.id}: {len(tokens)} tokens, "
                        f"{len(sentences)} sentences, {len(entities)} entities")
            
            return processed_doc
            
        except Exception as e:
            raise PreprocessingError(f"Failed to process paper {paper.id}: {e}")
    
    def _extract_tokens(self, doc: Doc) -> List[Token]:
        """Extract tokens with linguistic annotations.
        
        Args:
            doc: spaCy document.
            
        Returns:
            List of annotated tokens.
        """
        tokens = []
        
        for token in doc:
            token_obj = Token(
                text=token.text,
                lemma=token.lemma_,
                pos=token.pos_,
                tag=token.tag_,
                dep=token.dep_,
                is_alpha=token.is_alpha,
                is_stop=token.is_stop,
                is_punct=token.is_punct,
            )
            tokens.append(token_obj)
        
        return tokens
    
    def _extract_sentences(self, doc: Doc) -> List[Sentence]:
        """Extract sentences with tokens and entities.
        
        Args:
            doc: spaCy document.
            
        Returns:
            List of sentences with annotations.
        """
        sentences = []
        
        for sent in doc.sents:
            # Extract tokens for this sentence
            sent_tokens = []
            for token in sent:
                token_obj = Token(
                    text=token.text,
                    lemma=token.lemma_,
                    pos=token.pos_,
                    tag=token.tag_,
                    dep=token.dep_,
                    is_alpha=token.is_alpha,
                    is_stop=token.is_stop,
                    is_punct=token.is_punct,
                )
                sent_tokens.append(token_obj)
            
            # Extract entities for this sentence
            sent_entities = []
            for ent in doc.ents:
                if sent.start <= ent.start < sent.end:
                    entity_obj = NamedEntity(
                        text=ent.text,
                        label=ent.label_,
                        start=ent.start_char - sent.start_char,
                        end=ent.end_char - sent.start_char,
                        confidence=1.0,  # spaCy doesn't provide confidence scores
                    )
                    sent_entities.append(entity_obj)
            
            sentence_obj = Sentence(
                text=sent.text,
                tokens=sent_tokens,
                entities=sent_entities,
                start=sent.start_char,
                end=sent.end_char,
            )
            sentences.append(sentence_obj)
        
        return sentences
    
    def _extract_entities(self, doc: Doc) -> List[NamedEntity]:
        """Extract named entities.
        
        Args:
            doc: spaCy document.
            
        Returns:
            List of named entities.
        """
        entities = []
        
        for ent in doc.ents:
            entity_obj = NamedEntity(
                text=ent.text,
                label=ent.label_,
                start=ent.start_char,
                end=ent.end_char,
                confidence=1.0,  # spaCy doesn't provide confidence scores
            )
            entities.append(entity_obj)
        
        return entities
    
    def _extract_dependency_tree(self, doc: Doc) -> DependencyTree:
        """Extract dependency parse tree.
        
        Args:
            doc: spaCy document.
            
        Returns:
            Dependency tree representation.
        """
        # Find the root token
        root_token = None
        for token in doc:
            if token.dep_ == "ROOT":
                root_token = Token(
                    text=token.text,
                    lemma=token.lemma_,
                    pos=token.pos_,
                    tag=token.tag_,
                    dep=token.dep_,
                    is_alpha=token.is_alpha,
                    is_stop=token.is_stop,
                    is_punct=token.is_punct,
                )
                break
        
        if root_token is None:
            # Fallback: use first token as root
            first_token = doc[0] if doc else None
            if first_token:
                root_token = Token(
                    text=first_token.text,
                    lemma=first_token.lemma_,
                    pos=first_token.pos_,
                    tag=first_token.tag_,
                    dep=first_token.dep_,
                    is_alpha=first_token.is_alpha,
                    is_stop=first_token.is_stop,
                    is_punct=first_token.is_punct,
                )
        
        # Extract dependency relations
        relations = []
        for token in doc:
            if token.head != token:  # Skip self-references
                head_token = Token(
                    text=token.head.text,
                    lemma=token.head.lemma_,
                    pos=token.head.pos_,
                    tag=token.head.tag_,
                    dep=token.head.dep_,
                    is_alpha=token.head.is_alpha,
                    is_stop=token.head.is_stop,
                    is_punct=token.head.is_punct,
                )
                
                dependent_token = Token(
                    text=token.text,
                    lemma=token.lemma_,
                    pos=token.pos_,
                    tag=token.tag_,
                    dep=token.dep_,
                    is_alpha=token.is_alpha,
                    is_stop=token.is_stop,
                    is_punct=token.is_punct,
                )
                
                relations.append((head_token, token.dep_, dependent_token))
        
        return DependencyTree(
            root=root_token,
            relations=relations,
        )
    
    def get_model_info(self) -> dict:
        """Get information about the loaded spaCy model.
        
        Returns:
            Dictionary with model information.
        """
        return {
            "model_name": self.model_name,
            "pipeline_components": self.nlp.pipe_names,
            "model_version": self.nlp.meta.get("version", "unknown"),
            "language": self.nlp.lang,
            "max_length": self.nlp.max_length,
        }
