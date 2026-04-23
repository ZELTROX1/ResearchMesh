"""
Statistical analysis implementation using TF-IDF and similarity computation.

This module implements statistical analysis of document corpora including
TF-IDF vectorization, cosine similarity calculation, keyword extraction,
and document clustering based on statistical similarity.
"""

import logging
import time
from typing import Any, List, Optional

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from ..core.config import get_config
from ..core.interfaces import IStatisticalAnalyzer, StatisticalAnalysisError
from ..core.models import (
    DocumentCluster,
    Keyword,
    ProcessedDocument,
    StatisticalResults,
)


logger = logging.getLogger(__name__)


class StatisticalAnalyzer(IStatisticalAnalyzer):
    """Statistical analyzer using TF-IDF and similarity computation."""
    
    def __init__(self, 
                 max_features: Optional[int] = None,
                 min_df: int = 1,
                 max_df: float = 0.95,
                 ngram_range: tuple = (1, 2)):
        """Initialize the statistical analyzer.
        
        Args:
            max_features: Maximum number of features for TF-IDF. If None, uses all features.
            min_df: Minimum document frequency for terms.
            max_df: Maximum document frequency for terms (as fraction).
            ngram_range: Range of n-grams to extract.
        """
        self.config = get_config()
        self.max_features = max_features
        self.min_df = min_df
        self.max_df = max_df
        self.ngram_range = ngram_range

        # Initialize TF-IDF vectorizer
        self.vectorizer = self._create_vectorizer(
            min_df=self.min_df,
            max_df=self.max_df,
            ngram_range=self.ngram_range,
            stop_words="english",
        )
        
        # Cache for computed results
        self._tfidf_matrix = None
        self._feature_names = None
        self._similarity_matrix = None
        self._document_ids: List[str] = []

    def _create_vectorizer(
        self,
        min_df: int | float,
        max_df: int | float,
        ngram_range: tuple[int, int],
        stop_words: Optional[str],
    ) -> TfidfVectorizer:
        """Create a TF-IDF vectorizer with consistent defaults."""
        return TfidfVectorizer(
            max_features=self.max_features,
            min_df=min_df,
            max_df=max_df,
            ngram_range=ngram_range,
            stop_words=stop_words,
            lowercase=True,
            norm="l2",
            use_idf=True,
            smooth_idf=True,
            sublinear_tf=True,
        )

    def _build_fallback_vectorizers(self, document_count: int) -> list[TfidfVectorizer]:
        """Build progressively relaxed vectorizer candidates for sparse corpora."""
        safe_max_df = 1.0 if document_count <= 3 else max(self.max_df, 0.99)

        return [
            # Primary configuration
            self._create_vectorizer(
                min_df=self.min_df,
                max_df=self.max_df,
                ngram_range=self.ngram_range,
                stop_words="english",
            ),
            # Relax frequent-term pruning for tiny corpora
            self._create_vectorizer(
                min_df=1,
                max_df=safe_max_df,
                ngram_range=self.ngram_range,
                stop_words="english",
            ),
            # Restrict to unigrams to avoid over-pruning sparse bigrams
            self._create_vectorizer(
                min_df=1,
                max_df=1.0,
                ngram_range=(1, 1),
                stop_words="english",
            ),
            # Last resort: include stop words to guarantee minimal vocabulary
            self._create_vectorizer(
                min_df=1,
                max_df=1.0,
                ngram_range=(1, 1),
                stop_words=None,
            ),
        ]
    
    def compute_tfidf(self, documents: List[ProcessedDocument]) -> csr_matrix:
        """Generate TF-IDF representation of corpus.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            TF-IDF matrix (scipy sparse matrix).
            
        Raises:
            StatisticalAnalysisError: If TF-IDF computation fails.
        """
        logger.info(f"Computing TF-IDF for {len(documents)} documents")
        start_time = time.time()
        
        try:
            # Extract text from documents
            texts = [doc.original_text for doc in documents]
            self._document_ids = [doc.paper_id for doc in documents]
            
            if not texts:
                raise StatisticalAnalysisError("No documents provided for TF-IDF computation")
            
            # Fit and transform documents with graceful fallback for sparse corpora
            last_error: Optional[Exception] = None
            tfidf_matrix = None
            selected_vectorizer = None

            candidates = self._build_fallback_vectorizers(len(texts))
            for candidate in candidates:
                try:
                    candidate_matrix = candidate.fit_transform(texts)
                    if candidate_matrix.shape[1] == 0:
                        raise ValueError("Vectorizer produced an empty vocabulary")

                    tfidf_matrix = candidate_matrix
                    selected_vectorizer = candidate
                    break
                except ValueError as exc:
                    last_error = exc
                    logger.warning("TF-IDF candidate failed, retrying with relaxed settings: %s", exc)

            if tfidf_matrix is None or selected_vectorizer is None:
                raise StatisticalAnalysisError(
                    f"Unable to compute TF-IDF after fallback attempts: {last_error}"
                )

            # Keep the selected vectorizer for downstream keyword extraction and diagnostics
            self.vectorizer = selected_vectorizer
            
            # Store feature names for keyword extraction
            self._feature_names = self.vectorizer.get_feature_names_out()
            
            # Cache the matrix
            self._tfidf_matrix = tfidf_matrix
            
            processing_time = time.time() - start_time
            total_cells = max(1, int(np.prod(tfidf_matrix.shape)))
            density = tfidf_matrix.nnz / total_cells

            logger.info(
                "TF-IDF computation completed in %.2fs: shape %s, density %.4f, min_df=%s, max_df=%s, ngram_range=%s, stop_words=%s",
                processing_time,
                tfidf_matrix.shape,
                density,
                self.vectorizer.min_df,
                self.vectorizer.max_df,
                self.vectorizer.ngram_range,
                self.vectorizer.stop_words,
            )
            
            return tfidf_matrix
            
        except Exception as e:
            raise StatisticalAnalysisError(f"TF-IDF computation failed: {e}")
    
    def calculate_similarity(self, tfidf_matrix: csr_matrix) -> np.ndarray:
        """Compute pairwise cosine similarities.
        
        Args:
            tfidf_matrix: TF-IDF matrix from compute_tfidf.
            
        Returns:
            Similarity matrix with pairwise cosine similarities.
            
        Raises:
            StatisticalAnalysisError: If similarity calculation fails.
        """
        logger.info("Computing pairwise cosine similarities")
        start_time = time.time()
        
        try:
            # Compute cosine similarity matrix
            similarity_matrix = cosine_similarity(tfidf_matrix)
            
            # Ensure diagonal is exactly 1.0 (numerical precision)
            np.fill_diagonal(similarity_matrix, 1.0)
            
            # Cache the matrix
            self._similarity_matrix = similarity_matrix
            
            processing_time = time.time() - start_time
            logger.info(f"Similarity computation completed in {processing_time:.2f}s: "
                       f"shape {similarity_matrix.shape}")
            
            # Log similarity statistics
            upper_triangle = np.triu(similarity_matrix, k=1)
            non_zero_similarities = upper_triangle[upper_triangle > 0]
            
            if len(non_zero_similarities) > 0:
                logger.info(f"Similarity statistics: "
                           f"mean={np.mean(non_zero_similarities):.3f}, "
                           f"std={np.std(non_zero_similarities):.3f}, "
                           f"max={np.max(non_zero_similarities):.3f}")
            
            return similarity_matrix
            
        except Exception as e:
            raise StatisticalAnalysisError(f"Similarity calculation failed: {e}")
    
    def extract_keywords(self, tfidf_matrix: csr_matrix, top_k: int = 50) -> List[Keyword]:
        """Extract top keywords by TF-IDF score.
        
        Args:
            tfidf_matrix: TF-IDF matrix from compute_tfidf.
            top_k: Number of top keywords to extract.
            
        Returns:
            List of keywords ranked by TF-IDF score.
            
        Raises:
            StatisticalAnalysisError: If keyword extraction fails.
        """
        logger.info(f"Extracting top {top_k} keywords")
        start_time = time.time()
        
        try:
            if self._feature_names is None:
                raise StatisticalAnalysisError("Feature names not available. Run compute_tfidf first.")
            
            # Calculate mean TF-IDF scores across all documents
            mean_scores = np.array(tfidf_matrix.mean(axis=0)).flatten()
            
            # Get top features by mean TF-IDF score
            top_indices = np.argsort(mean_scores)[::-1][:top_k]
            
            keywords = []
            for i, idx in enumerate(top_indices):
                term = self._feature_names[idx]
                score = mean_scores[idx]
                
                # Calculate document frequency
                doc_freq = np.sum(tfidf_matrix[:, idx] > 0)
                
                # Calculate term frequency (sum across all documents)
                term_freq = int(tfidf_matrix[:, idx].sum())
                
                keyword = Keyword(
                    term=term,
                    score=float(score),
                    frequency=term_freq,
                    document_frequency=int(doc_freq),
                )
                keywords.append(keyword)
            
            processing_time = time.time() - start_time
            logger.info(f"Keyword extraction completed in {processing_time:.2f}s")
            
            # Log top keywords
            if keywords:
                top_terms = [kw.term for kw in keywords[:10]]
                logger.info(f"Top 10 keywords: {', '.join(top_terms)}")
            
            return keywords
            
        except Exception as e:
            raise StatisticalAnalysisError(f"Keyword extraction failed: {e}")
    
    def cluster_documents(self, similarity_matrix: np.ndarray, 
                         threshold: float = 0.7) -> List[DocumentCluster]:
        """Cluster documents based on similarity.
        
        Args:
            similarity_matrix: Pairwise similarity matrix.
            threshold: Similarity threshold for clustering.
            
        Returns:
            List of document clusters.
            
        Raises:
            StatisticalAnalysisError: If clustering fails.
        """
        logger.info(f"Clustering documents with threshold {threshold}")
        start_time = time.time()
        
        try:
            n_docs = similarity_matrix.shape[0]
            
            if n_docs < 2:
                logger.warning("Cannot cluster with fewer than 2 documents")
                return []
            
            # Convert similarity to distance
            distance_matrix = 1.0 - similarity_matrix
            
            # Use agglomerative clustering with distance threshold
            clustering = AgglomerativeClustering(
                n_clusters=None,
                distance_threshold=1.0 - threshold,
                metric='precomputed',
                linkage='average'
            )
            
            cluster_labels = clustering.fit_predict(distance_matrix)
            
            # Group documents by cluster
            clusters_dict = {}
            for doc_idx, cluster_id in enumerate(cluster_labels):
                if cluster_id not in clusters_dict:
                    clusters_dict[cluster_id] = []
                clusters_dict[cluster_id].append(doc_idx)
            
            # Create DocumentCluster objects
            clusters = []
            min_cluster_size = self.config.similarity.min_cluster_size
            
            for cluster_id, doc_indices in clusters_dict.items():
                if len(doc_indices) >= min_cluster_size:
                    # Calculate cluster centroid
                    cluster_similarities = similarity_matrix[np.ix_(doc_indices, doc_indices)]
                    centroid = np.mean(cluster_similarities, axis=0)
                    
                    cluster = DocumentCluster(
                        id=f"statistical_cluster_{cluster_id}",
                        paper_ids=[
                            self._document_ids[idx] if idx < len(self._document_ids) else str(idx)
                            for idx in doc_indices
                        ],
                        centroid=centroid,
                        similarity_threshold=threshold,
                        cluster_type="statistical"
                    )
                    clusters.append(cluster)
            
            processing_time = time.time() - start_time
            logger.info(f"Document clustering completed in {processing_time:.2f}s: "
                       f"{len(clusters)} clusters from {len(clusters_dict)} initial groups")
            
            return clusters
            
        except Exception as e:
            raise StatisticalAnalysisError(f"Document clustering failed: {e}")
    
    def identify_highly_related_pairs(self, similarity_matrix: np.ndarray, 
                                    threshold: float = 0.8) -> List[tuple]:
        """Identify pairs of highly related documents.
        
        Args:
            similarity_matrix: Pairwise similarity matrix.
            threshold: Threshold for high similarity.
            
        Returns:
            List of (doc1_idx, doc2_idx, similarity_score) tuples.
        """
        logger.info(f"Identifying highly related pairs with threshold {threshold}")
        
        highly_related = []
        n_docs = similarity_matrix.shape[0]
        
        for i in range(n_docs):
            for j in range(i + 1, n_docs):
                similarity = similarity_matrix[i, j]
                if similarity > threshold:
                    highly_related.append((i, j, similarity))
        
        # Sort by similarity score (descending)
        highly_related.sort(key=lambda x: x[2], reverse=True)
        
        logger.info(f"Found {len(highly_related)} highly related document pairs")
        
        return highly_related
    
    def generate_term_frequency_distribution(self, tfidf_matrix: csr_matrix) -> dict:
        """Generate term frequency distribution for the corpus.
        
        Args:
            tfidf_matrix: TF-IDF matrix.
            
        Returns:
            Dictionary mapping terms to their corpus frequencies.
        """
        if self._feature_names is None:
            raise StatisticalAnalysisError("Feature names not available")
        
        # Calculate term frequencies across corpus
        term_frequencies = {}
        
        for i, term in enumerate(self._feature_names):
            # Sum TF-IDF scores across all documents for this term
            freq = float(tfidf_matrix[:, i].sum())
            term_frequencies[term] = freq
        
        return term_frequencies
    
    def analyze(self, documents: List[ProcessedDocument]) -> StatisticalResults:
        """Perform complete statistical analysis.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            Complete statistical analysis results.
            
        Raises:
            StatisticalAnalysisError: If analysis fails.
        """
        logger.info(f"Starting complete statistical analysis for {len(documents)} documents")
        start_time = time.time()
        
        try:
            # Step 1: Compute TF-IDF
            tfidf_matrix = self.compute_tfidf(documents)
            
            # Step 2: Calculate similarity matrix
            similarity_matrix = self.calculate_similarity(tfidf_matrix)
            
            # Step 3: Extract keywords
            keywords = self.extract_keywords(tfidf_matrix, top_k=50)
            
            # Step 4: Cluster documents
            clusters = self.cluster_documents(
                similarity_matrix, 
                threshold=self.config.similarity.statistical_threshold
            )
            
            # Create results object
            results = StatisticalResults(
                tfidf_matrix=tfidf_matrix,
                similarity_matrix=similarity_matrix,
                keywords=keywords,
                document_clusters=clusters,
            )
            
            processing_time = time.time() - start_time
            logger.info(f"Statistical analysis completed in {processing_time:.2f}s")
            
            return results
            
        except Exception as e:
            raise StatisticalAnalysisError(f"Statistical analysis failed: {e}")
    
    def get_vectorizer_info(self) -> dict:
        """Get information about the TF-IDF vectorizer.
        
        Returns:
            Dictionary with vectorizer configuration.
        """
        return {
            "max_features": self.max_features,
            "min_df": self.min_df,
            "max_df": self.max_df,
            "ngram_range": self.ngram_range,
            "vocabulary_size": len(self._feature_names) if self._feature_names is not None else 0,
            "stop_words": "english",
            "normalization": "l2",
        }
    
    def get_similarity_statistics(self) -> Optional[dict]:
        """Get statistics about the similarity matrix.
        
        Returns:
            Dictionary with similarity statistics or None if not computed.
        """
        if self._similarity_matrix is None:
            return None
        
        # Extract upper triangle (excluding diagonal)
        upper_triangle = np.triu(self._similarity_matrix, k=1)
        similarities = upper_triangle[upper_triangle > 0]
        
        if len(similarities) == 0:
            return None
        
        return {
            "mean_similarity": float(np.mean(similarities)),
            "std_similarity": float(np.std(similarities)),
            "min_similarity": float(np.min(similarities)),
            "max_similarity": float(np.max(similarities)),
            "median_similarity": float(np.median(similarities)),
            "num_pairs": len(similarities),
        }
