"""
Topic modeling implementation using LDA and BERTopic.

This module implements topic discovery and analysis using both traditional
Latent Dirichlet Allocation (LDA) and modern transformer-based BERTopic
approaches. It provides automatic topic number selection, topic assignment
with confidence scores, and ensemble methods combining both approaches.
"""

import logging
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from bertopic import BERTopic
from gensim import corpora, models
from gensim.models import CoherenceModel
from hdbscan import HDBSCAN
from sklearn.feature_extraction.text import CountVectorizer
from umap import UMAP

from ..core.config import get_config
from ..core.interfaces import ITopicModeler, TopicModelingError
from ..core.models import (
    Embedding,
    ProcessedDocument,
    Topic,
    TopicAssignment,
    TopicResults,
)


logger = logging.getLogger(__name__)


class TopicModeler(ITopicModeler):
    """Topic modeler using LDA and BERTopic approaches."""
    
    def __init__(self, 
                 min_topics: int = 3,
                 max_topics: int = 10,
                 random_state: int = 42):
        """Initialize the topic modeler.
        
        Args:
            min_topics: Minimum number of topics to discover.
            max_topics: Maximum number of topics to discover.
            random_state: Random state for reproducibility.
        """
        self.config = get_config()
        self.min_topics = min_topics
        self.max_topics = max_topics
        self.random_state = random_state
        
        # Model storage
        self.lda_model = None
        self.bertopic_model = None
        self.dictionary = None
        self.corpus = None
        
        # Topic caches
        self._lda_topics = []
        self._bert_topics = []
        self._topic_assignments = []
    
    def _prepare_texts_for_lda(self, documents: List[ProcessedDocument]) -> Tuple[List[List[str]], corpora.Dictionary]:
        """Prepare texts for LDA modeling.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            Tuple of (tokenized_texts, gensim_dictionary).
        """
        logger.info("Preparing texts for LDA modeling")
        
        # Extract meaningful tokens (exclude stop words, punctuation)
        tokenized_texts = []
        for doc in documents:
            tokens = [
                token.lemma.lower() 
                for token in doc.tokens 
                if token.is_alpha and not token.is_stop and len(token.lemma) > 1  # Reduced from 2 to 1
            ]
            # If no tokens after filtering, use all alphabetic tokens
            if not tokens:
                tokens = [
                    token.lemma.lower() 
                    for token in doc.tokens 
                    if token.is_alpha and len(token.lemma) > 1
                ]
            tokenized_texts.append(tokens)
        
        # Create Gensim dictionary
        dictionary = corpora.Dictionary(tokenized_texts)
        
        # More lenient filtering for small corpora
        corpus_size = len(documents)
        if corpus_size <= 5:
            # Very lenient for small corpora
            dictionary.filter_extremes(
                no_below=1,  # Allow tokens that appear in at least 1 document
                no_above=1.0,  # Allow all tokens
                keep_n=2000
            )
        elif corpus_size <= 10:
            # Lenient for small corpora
            dictionary.filter_extremes(
                no_below=1,  # Allow tokens that appear in at least 1 document
                no_above=0.9,  # Allow tokens that appear in up to 90% of documents
                keep_n=2000
            )
        else:
            # Standard filtering for larger corpora
            dictionary.filter_extremes(
                no_below=2,  # Ignore tokens that appear in less than 2 documents
                no_above=0.8,  # Ignore tokens that appear in more than 80% of documents
                keep_n=2000
            )
        
        logger.info(f"Created dictionary with {len(dictionary)} unique tokens")
        return tokenized_texts, dictionary
    
    def _determine_optimal_topic_count(self, 
                                     tokenized_texts: List[List[str]], 
                                     dictionary: corpora.Dictionary,
                                     corpus_size: int) -> int:
        """Determine optimal number of topics based on corpus size and coherence.
        
        Args:
            tokenized_texts: Tokenized texts for coherence calculation.
            dictionary: Gensim dictionary.
            corpus_size: Size of the corpus.
            
        Returns:
            Optimal number of topics.
        """
        logger.info("Determining optimal number of topics")
        
        # Base topic count on corpus size
        if corpus_size <= 10:
            base_topics = 3
        elif corpus_size <= 30:
            base_topics = min(5, corpus_size // 3)
        elif corpus_size <= 50:
            base_topics = min(7, corpus_size // 5)
        else:
            base_topics = min(10, corpus_size // 8)
        
        # Ensure within bounds
        optimal_topics = max(self.min_topics, min(self.max_topics, base_topics))
        
        # If we have enough documents, test coherence for different topic counts
        if corpus_size >= 10:
            try:
                corpus_bow = [dictionary.doc2bow(text) for text in tokenized_texts]
                coherence_scores = []
                topic_range = range(
                    max(2, optimal_topics - 1), 
                    min(self.max_topics + 1, optimal_topics + 3)
                )
                
                for num_topics in topic_range:
                    # Quick LDA model for coherence testing
                    temp_model = models.LdaModel(
                        corpus_bow,
                        num_topics=num_topics,
                        id2word=dictionary,
                        passes=5,
                        random_state=self.random_state,
                        alpha='auto',
                        eta='auto'
                    )
                    
                    # Calculate coherence
                    coherence_model = CoherenceModel(
                        model=temp_model,
                        texts=tokenized_texts,
                        dictionary=dictionary,
                        coherence='c_v'
                    )
                    coherence_score = coherence_model.get_coherence()
                    coherence_scores.append((num_topics, coherence_score))
                    
                    logger.debug(f"Topics: {num_topics}, Coherence: {coherence_score:.3f}")
                
                # Select topic count with highest coherence
                if coherence_scores:
                    optimal_topics = max(coherence_scores, key=lambda x: x[1])[0]
                    logger.info(f"Selected {optimal_topics} topics based on coherence optimization")
                
            except Exception as e:
                logger.warning(f"Coherence optimization failed, using base count: {e}")
        
        logger.info(f"Using {optimal_topics} topics for corpus of {corpus_size} documents")
        return optimal_topics
    
    def discover_topics_lda(self, documents: List[ProcessedDocument]) -> List[Topic]:
        """Apply Latent Dirichlet Allocation for topic discovery.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            List of discovered topics from LDA.
            
        Raises:
            TopicModelingError: If LDA modeling fails.
        """
        logger.info(f"Starting LDA topic discovery for {len(documents)} documents")
        start_time = time.time()
        
        try:
            # Prepare texts
            tokenized_texts, dictionary = self._prepare_texts_for_lda(documents)
            self.dictionary = dictionary
            
            # Create corpus
            corpus = [dictionary.doc2bow(text) for text in tokenized_texts]
            self.corpus = corpus
            
            if not corpus or all(len(doc) == 0 for doc in corpus):
                raise TopicModelingError("No valid tokens found for LDA modeling")
            
            # Determine optimal number of topics
            num_topics = self._determine_optimal_topic_count(
                tokenized_texts, dictionary, len(documents)
            )
            
            # Train LDA model
            logger.info(f"Training LDA model with {num_topics} topics")
            self.lda_model = models.LdaModel(
                corpus,
                num_topics=num_topics,
                id2word=dictionary,
                passes=20,
                iterations=400,
                random_state=self.random_state,
                alpha='auto',  # Automatic alpha optimization
                eta='auto',    # Automatic eta optimization
                per_word_topics=True,
                eval_every=None  # Don't evaluate perplexity during training
            )
            
            # Calculate coherence score
            coherence_model = CoherenceModel(
                model=self.lda_model,
                texts=tokenized_texts,
                dictionary=dictionary,
                coherence='c_v'
            )
            coherence_score = coherence_model.get_coherence()
            
            # Extract topics
            topics = []
            for topic_id in range(num_topics):
                # Get top words for this topic
                topic_words = self.lda_model.show_topic(topic_id, topn=10)
                keywords = [word for word, _ in topic_words]
                
                # Generate human-readable label
                label = self._generate_topic_label(keywords, f"LDA Topic {topic_id}")
                
                # Find representative papers
                representative_papers = self._find_representative_papers_lda(
                    topic_id, documents, corpus
                )
                
                # Get topic probability distribution
                topic_dist = dict(topic_words)
                
                topic = Topic(
                    id=f"lda_topic_{topic_id}",
                    label=label,
                    keywords=keywords,
                    coherence_score=coherence_score,
                    representative_papers=representative_papers,
                    probability_distribution=topic_dist
                )
                topics.append(topic)
            
            self._lda_topics = topics
            
            processing_time = time.time() - start_time
            logger.info(f"LDA topic discovery completed in {processing_time:.2f}s: "
                       f"{len(topics)} topics, coherence={coherence_score:.3f}")
            
            return topics
            
        except Exception as e:
            raise TopicModelingError(f"LDA topic discovery failed: {e}")
    
    def discover_topics_bert(self, 
                           documents: List[ProcessedDocument], 
                           embeddings: List[Embedding]) -> List[Topic]:
        """Apply BERTopic for transformer-based topic modeling.
        
        Args:
            documents: List of processed documents.
            embeddings: Document embeddings for BERTopic.
            
        Returns:
            List of discovered topics from BERTopic.
            
        Raises:
            TopicModelingError: If BERTopic modeling fails.
        """
        logger.info(f"Starting BERTopic discovery for {len(documents)} documents")
        start_time = time.time()
        
        try:
            # Extract texts and embeddings
            texts = [doc.original_text for doc in documents]
            embedding_matrix = np.vstack([emb.vector for emb in embeddings])
            
            # For very small datasets (< 4 documents), create a simple fallback topic
            if len(documents) < 4:
                logger.warning(f"Dataset too small for BERTopic ({len(documents)} documents), creating fallback topic")
                topics = [Topic(
                    id="bert_topic_0",
                    label="General Research",
                    keywords=["research", "study", "analysis", "method", "result"],
                    coherence_score=0.5,
                    representative_papers=[doc.paper_id for doc in documents]
                )]
                self._bert_topics = topics
                return topics
            
            # Configure UMAP for dimensionality reduction
            # Adjust parameters for small datasets
            n_components = min(2, len(documents) - 1) if len(documents) <= 5 else 5
            n_neighbors = min(3, len(documents) - 1) if len(documents) <= 5 else min(15, len(documents) - 1)
            
            umap_model = UMAP(
                n_neighbors=n_neighbors,
                n_components=n_components,
                min_dist=0.0,
                metric='cosine',
                random_state=self.random_state
            )
            
            # Configure HDBSCAN for clustering
            # For very small datasets, use a smaller min_cluster_size
            min_cluster_size = max(2, len(documents) // 5) if len(documents) > 5 else 2
            hdbscan_model = HDBSCAN(
                min_cluster_size=min_cluster_size,
                metric='euclidean',
                cluster_selection_method='eom',
                prediction_data=True
            )
            
            # Configure vectorizer for topic representation
            vectorizer_model = CountVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                min_df=1,
                max_features=1000
            )
            
            # Create BERTopic model
            self.bertopic_model = BERTopic(
                umap_model=umap_model,
                hdbscan_model=hdbscan_model,
                vectorizer_model=vectorizer_model,
                verbose=False,
                calculate_probabilities=True
            )
            
            # Fit the model
            logger.info("Fitting BERTopic model")
            topics_ids, probabilities = self.bertopic_model.fit_transform(texts, embedding_matrix)
            
            # Get topic information
            topic_info = self.bertopic_model.get_topic_info()
            
            # Filter out noise topic (-1)
            valid_topics = topic_info[topic_info.Topic != -1]
            
            if len(valid_topics) == 0:
                logger.warning("BERTopic found no valid topics, creating single topic")
                # Create a single topic containing all documents
                topics = [Topic(
                    id="bert_topic_0",
                    label="General Research",
                    keywords=["research", "study", "analysis", "method", "result"],
                    coherence_score=0.5,
                    representative_papers=[doc.paper_id for doc in documents]
                )]
            else:
                topics = []
                for _, row in valid_topics.iterrows():
                    topic_id = int(row['Topic'])
                    
                    # Get topic keywords
                    topic_words = self.bertopic_model.get_topic(topic_id)
                    if topic_words:
                        keywords = [word for word, _ in topic_words[:10]]
                    else:
                        keywords = ["topic", "research", "study"]
                    
                    # Generate label
                    label = self._generate_topic_label(keywords, f"BERTopic {topic_id}")
                    
                    # Find representative papers
                    representative_papers = self._find_representative_papers_bert(
                        topic_id, topics_ids, documents
                    )
                    
                    # Calculate coherence (simplified)
                    coherence_score = min(1.0, max(0.0, len(representative_papers) / len(documents)))
                    
                    topic = Topic(
                        id=f"bert_topic_{topic_id}",
                        label=label,
                        keywords=keywords,
                        coherence_score=coherence_score,
                        representative_papers=representative_papers
                    )
                    topics.append(topic)
            
            self._bert_topics = topics
            
            processing_time = time.time() - start_time
            logger.info(f"BERTopic discovery completed in {processing_time:.2f}s: "
                       f"{len(topics)} topics")
            
            return topics
            
        except Exception as e:
            raise TopicModelingError(f"BERTopic discovery failed: {e}")
    
    def _generate_topic_label(self, keywords: List[str], fallback: str) -> str:
        """Generate human-readable topic label from keywords.
        
        Args:
            keywords: List of topic keywords.
            fallback: Fallback label if generation fails.
            
        Returns:
            Human-readable topic label.
        """
        if not keywords:
            return fallback
        
        # Simple heuristic: use top 2-3 keywords
        if len(keywords) >= 3:
            return f"{keywords[0].title()} & {keywords[1].title()}"
        elif len(keywords) >= 2:
            return f"{keywords[0].title()} & {keywords[1].title()}"
        else:
            return keywords[0].title()
    
    def _find_representative_papers_lda(self, 
                                      topic_id: int,
                                      documents: List[ProcessedDocument],
                                      corpus: List[List[Tuple[int, float]]]) -> List[str]:
        """Find representative papers for an LDA topic.
        
        Args:
            topic_id: LDA topic ID.
            documents: List of processed documents.
            corpus: Gensim corpus.
            
        Returns:
            List of representative paper IDs.
        """
        if not self.lda_model:
            return []
        
        representative_papers = []
        topic_threshold = 0.1  # Minimum topic probability
        
        for doc_idx, doc_bow in enumerate(corpus):
            if doc_idx >= len(documents):
                continue
                
            # Get topic distribution for this document
            doc_topics = self.lda_model.get_document_topics(doc_bow, minimum_probability=0.0)
            
            # Find probability for our topic
            topic_prob = 0.0
            for tid, prob in doc_topics:
                if tid == topic_id:
                    topic_prob = prob
                    break
            
            # Add to representative papers if above threshold
            if topic_prob >= topic_threshold:
                representative_papers.append(documents[doc_idx].paper_id)
        
        return representative_papers
    
    def _find_representative_papers_bert(self, 
                                       topic_id: int,
                                       topic_assignments: List[int],
                                       documents: List[ProcessedDocument]) -> List[str]:
        """Find representative papers for a BERTopic topic.
        
        Args:
            topic_id: BERTopic topic ID.
            topic_assignments: List of topic assignments for each document.
            documents: List of processed documents.
            
        Returns:
            List of representative paper IDs.
        """
        representative_papers = []
        
        for doc_idx, assigned_topic in enumerate(topic_assignments):
            if assigned_topic == topic_id and doc_idx < len(documents):
                representative_papers.append(documents[doc_idx].paper_id)
        
        return representative_papers
    
    def assign_topics(self, 
                     documents: List[ProcessedDocument], 
                     topics: List[Topic]) -> List[TopicAssignment]:
        """Assign documents to discovered topics with confidence scores.
        
        Args:
            documents: List of processed documents.
            topics: List of discovered topics.
            
        Returns:
            List of topic assignments for each document.
            
        Raises:
            TopicModelingError: If topic assignment fails.
        """
        logger.info(f"Assigning {len(documents)} documents to {len(topics)} topics")
        start_time = time.time()
        
        try:
            assignments = []
            
            for doc in documents:
                topic_scores = {}
                
                # LDA-based assignment
                if self.lda_model and self.corpus:
                    lda_scores = self._assign_topics_lda(doc)
                    for topic_id, score in lda_scores.items():
                        topic_scores[topic_id] = topic_scores.get(topic_id, 0.0) + 0.4 * score
                
                # BERTopic-based assignment
                if self.bertopic_model:
                    bert_scores = self._assign_topics_bert(doc)
                    for topic_id, score in bert_scores.items():
                        topic_scores[topic_id] = topic_scores.get(topic_id, 0.0) + 0.6 * score
                
                # Ensure at least one assignment
                if not topic_scores and topics:
                    # Assign to first topic with low confidence
                    topic_scores[topics[0].id] = 0.1
                
                # Normalize scores
                if topic_scores:
                    total_score = sum(topic_scores.values())
                    if total_score > 0:
                        topic_scores = {tid: score / total_score for tid, score in topic_scores.items()}
                
                # Find primary topic
                primary_topic = max(topic_scores.keys(), key=lambda k: topic_scores[k]) if topic_scores else topics[0].id
                
                assignment = TopicAssignment(
                    paper_id=doc.paper_id,
                    topic_assignments=topic_scores,
                    primary_topic=primary_topic
                )
                assignments.append(assignment)
            
            self._topic_assignments = assignments
            
            processing_time = time.time() - start_time
            logger.info(f"Topic assignment completed in {processing_time:.2f}s")
            
            return assignments
            
        except Exception as e:
            raise TopicModelingError(f"Topic assignment failed: {e}")
    
    def _assign_topics_lda(self, document: ProcessedDocument) -> Dict[str, float]:
        """Assign topics using LDA model.
        
        Args:
            document: Document to assign topics to.
            
        Returns:
            Dictionary mapping topic IDs to confidence scores.
        """
        if not self.lda_model or not self.dictionary:
            return {}
        
        # Prepare document
        tokens = [
            token.lemma.lower() 
            for token in document.tokens 
            if token.is_alpha and not token.is_stop and len(token.lemma) > 2
        ]
        
        doc_bow = self.dictionary.doc2bow(tokens)
        
        if not doc_bow:
            return {}
        
        # Get topic distribution
        doc_topics = self.lda_model.get_document_topics(doc_bow, minimum_probability=0.01)
        
        # Convert to topic ID mapping
        topic_scores = {}
        for topic_idx, prob in doc_topics:
            topic_id = f"lda_topic_{topic_idx}"
            topic_scores[topic_id] = prob
        
        return topic_scores
    
    def _assign_topics_bert(self, document: ProcessedDocument) -> Dict[str, float]:
        """Assign topics using BERTopic model.
        
        Args:
            document: Document to assign topics to.
            
        Returns:
            Dictionary mapping topic IDs to confidence scores.
        """
        if not self.bertopic_model:
            return {}
        
        try:
            # Transform single document
            topics, probabilities = self.bertopic_model.transform([document.original_text])
            
            topic_scores = {}
            
            if len(topics) > 0 and topics[0] != -1:  # Not noise
                topic_id = f"bert_topic_{topics[0]}"
                
                # Use probability if available, otherwise use fixed confidence
                if probabilities is not None and len(probabilities) > 0:
                    confidence = float(np.max(probabilities[0]))
                else:
                    confidence = 0.7  # Default confidence
                
                topic_scores[topic_id] = confidence
            
            return topic_scores
            
        except Exception as e:
            logger.warning(f"BERTopic assignment failed for document {document.paper_id}: {e}")
            return {}
    
    def analyze(self, 
               documents: List[ProcessedDocument], 
               embeddings: List[Embedding]) -> TopicResults:
        """Perform complete topic modeling analysis.
        
        Args:
            documents: List of processed documents.
            embeddings: Document embeddings.
            
        Returns:
            Complete topic modeling results.
            
        Raises:
            TopicModelingError: If analysis fails.
        """
        logger.info(f"Starting complete topic modeling analysis for {len(documents)} documents")
        start_time = time.time()
        
        try:
            # Step 1: Discover topics using LDA
            lda_topics = self.discover_topics_lda(documents)
            
            # Step 2: Discover topics using BERTopic
            bert_topics = self.discover_topics_bert(documents, embeddings)
            
            # Step 3: Combine topics for assignment
            all_topics = lda_topics + bert_topics
            
            # Step 4: Assign documents to topics
            topic_assignments = self.assign_topics(documents, all_topics)
            
            # Step 5: Calculate coherence scores
            coherence_scores = {}
            for topic in all_topics:
                coherence_scores[topic.id] = topic.coherence_score
            
            # Create results object
            results = TopicResults(
                lda_topics=lda_topics,
                bert_topics=bert_topics,
                topic_assignments=topic_assignments,
                coherence_scores=coherence_scores
            )
            
            processing_time = time.time() - start_time
            logger.info(f"Topic modeling analysis completed in {processing_time:.2f}s: "
                       f"{len(lda_topics)} LDA topics, {len(bert_topics)} BERTopic topics")
            
            return results
            
        except Exception as e:
            raise TopicModelingError(f"Topic modeling analysis failed: {e}")
    
    def get_topic_words(self, topic_id: str, num_words: int = 10) -> List[Tuple[str, float]]:
        """Get top words for a specific topic.
        
        Args:
            topic_id: Topic identifier.
            num_words: Number of top words to return.
            
        Returns:
            List of (word, score) tuples.
        """
        if topic_id.startswith("lda_topic_") and self.lda_model:
            topic_idx = int(topic_id.split("_")[-1])
            return self.lda_model.show_topic(topic_idx, topn=num_words)
        
        elif topic_id.startswith("bert_topic_") and self.bertopic_model:
            topic_idx = int(topic_id.split("_")[-1])
            topic_words = self.bertopic_model.get_topic(topic_idx)
            return topic_words[:num_words] if topic_words else []
        
        return []
    
    def get_model_info(self) -> Dict[str, any]:
        """Get information about the loaded models.
        
        Returns:
            Dictionary with model information.
        """
        info = {
            "min_topics": self.min_topics,
            "max_topics": self.max_topics,
            "random_state": self.random_state,
            "lda_model_loaded": self.lda_model is not None,
            "bertopic_model_loaded": self.bertopic_model is not None,
        }
        
        if self.lda_model:
            info["lda_num_topics"] = self.lda_model.num_topics
            info["lda_passes"] = 20
            
        if self.bertopic_model:
            info["bertopic_num_topics"] = len(self.bertopic_model.get_topic_info()) - 1  # Exclude noise topic
            
        return info
