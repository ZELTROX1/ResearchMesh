"""
Semantic analysis implementation using transformer embeddings and FAISS clustering.

This module implements semantic analysis of document corpora using transformer-based
embeddings, FAISS for efficient similarity search, and semantic clustering based
on deep contextual understanding.
"""

import logging
import hashlib
import re
import time
from typing import List, Optional

import numpy as np

try:
    import faiss
except Exception:  # pragma: no cover - optional dependency
    faiss = None

try:
    import torch
except Exception:  # pragma: no cover - optional dependency
    torch = None

try:
    from sentence_transformers import SentenceTransformer
except Exception:  # pragma: no cover - optional dependency
    SentenceTransformer = None

from ..core.config import get_config
from ..core.interfaces import ISemanticAnalyzer, SemanticAnalysisError
from ..core.models import (
    Embedding,
    ProcessedDocument,
    SemanticCluster,
    SemanticResults,
)


logger = logging.getLogger(__name__)


class SemanticAnalyzer(ISemanticAnalyzer):
    """Semantic analyzer using transformer embeddings and FAISS clustering."""
    
    def __init__(self, 
                 model_name: Optional[str] = None,
                 device: Optional[str] = None,
                 batch_size: Optional[int] = None):
        """Initialize the semantic analyzer.
        
        Args:
            model_name: Name of the sentence transformer model.
            device: Device to use ('cpu', 'cuda', or None for auto).
            batch_size: Batch size for embedding generation.
        """
        self.config = get_config()
        self.performance_config = self.config.performance
        self.model_name = model_name or self.config.models.embedding_model
        self.batch_size = batch_size or self.config.models.batch_size
        self.batch_processing_threshold = self.performance_config.batch_processing_threshold
        self.memory_limit_bytes = int(self.performance_config.memory_limit_gb * (1024 ** 3))
        
        # Determine device
        if device is None:
            if (
                self.config.models.enable_gpu
                and torch is not None
                and torch.cuda.is_available()
            ):
                self.device = 'cuda'
            else:
                self.device = 'cpu'
                if self.config.models.enable_gpu:
                    logger.warning(
                        "GPU acceleration requested but unavailable. Falling back to CPU execution."
                    )
        else:
            self.device = device
        
        # Load the sentence transformer model
        self._load_model()
        
        # FAISS index for similarity search
        self.faiss_index = None
        self.embeddings_cache = {}
        self._document_ids: List[str] = []

    def _cache_key(self, paper_id: str, text: str) -> str:
        """Build a deterministic cache key for a document embedding."""
        digest = hashlib.sha1(text.encode("utf-8")).hexdigest()
        return f"{paper_id}:{digest}"

    def _get_process_memory_bytes(self) -> int:
        """Get approximate process memory usage in bytes.

        Returns:
            Approximate resident memory in bytes or 0 if unavailable.
        """
        try:
            import resource

            usage = resource.getrusage(resource.RUSAGE_SELF)
            # Linux reports ru_maxrss in KB; on macOS it is bytes.
            # This workspace runs on Linux, but we keep a portable branch.
            if usage.ru_maxrss < 10_000_000:
                return int(usage.ru_maxrss * 1024)
            return int(usage.ru_maxrss)
        except Exception:
            return 0

    def _calculate_effective_batch_size(self, corpus_size: int) -> int:
        """Resolve an adaptive batch size using corpus size and memory budget."""
        base_batch = max(1, self.batch_size)
        bytes_per_vector = max(1, self.embedding_dim * 4)
        # Reserve up to 20% of configured memory for the active embedding batch.
        target_budget = max(64 * 1024 * 1024, int(self.memory_limit_bytes * 0.2))
        budget_limited_batch = max(4, target_budget // bytes_per_vector)
        effective_batch = min(base_batch, budget_limited_batch)

        if corpus_size >= self.batch_processing_threshold:
            # Be conservative for larger corpora to reduce memory spikes.
            effective_batch = min(effective_batch, max(8, base_batch // 2))

        current_memory = self._get_process_memory_bytes()
        if current_memory and current_memory > int(self.memory_limit_bytes * 0.85):
            effective_batch = max(4, effective_batch // 2)

        return max(1, effective_batch)
        
    def _load_model(self) -> None:
        """Load the sentence transformer model."""
        try:
            logger.info(f"Loading sentence transformer model: {self.model_name}")
            if SentenceTransformer is None:
                raise RuntimeError("sentence-transformers is not available")
            self.model = SentenceTransformer(self.model_name, device=self.device)
            
            # Get embedding dimension
            self.embedding_dim = self.model.get_sentence_embedding_dimension()
            
            logger.info(f"Sentence transformer loaded: {self.model_name}, "
                       f"dimension: {self.embedding_dim}, device: {self.device}")
            
        except Exception as e:
            logger.warning(
                "Failed to load sentence transformer model '%s': %s. Falling back to deterministic hash embeddings.",
                self.model_name,
                e,
            )
            self.model = None
            self.embedding_dim = 384
            self.model_name = "deterministic-hash-embedding"
    
    def generate_embeddings(self, documents: List[ProcessedDocument]) -> List[Embedding]:
        """Generate transformer-based document embeddings.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            List of document embeddings.
            
        Raises:
            SemanticAnalysisError: If embedding generation fails.
        """
        logger.info(f"Generating embeddings for {len(documents)} documents")
        start_time = time.time()
        
        try:
            # Extract texts
            texts = [doc.original_text for doc in documents]
            self._document_ids = [doc.paper_id for doc in documents]
            
            if not texts:
                raise SemanticAnalysisError("No documents provided for embedding generation")
            
            effective_batch_size = self._calculate_effective_batch_size(len(texts))
            if effective_batch_size != self.batch_size:
                logger.info(
                    "Adjusted embedding batch size from %s to %s for corpus size %s",
                    self.batch_size,
                    effective_batch_size,
                    len(texts),
                )

            # Generate embeddings in batches
            all_embeddings = []
            
            total_batches = (len(texts) + effective_batch_size - 1) // effective_batch_size
            for i in range(0, len(texts), effective_batch_size):
                batch_texts = texts[i:i + effective_batch_size]
                batch_ids = self._document_ids[i:i + effective_batch_size]

                cached_vectors: List[Optional[np.ndarray]] = []
                missing_texts: List[str] = []
                missing_indices: List[int] = []

                for idx, (paper_id, text) in enumerate(zip(batch_ids, batch_texts)):
                    cache_key = self._cache_key(paper_id, text)
                    cached_vector = self.embeddings_cache.get(cache_key)
                    if cached_vector is None:
                        missing_indices.append(idx)
                        missing_texts.append(text)
                        cached_vectors.append(None)
                    else:
                        cached_vectors.append(cached_vector)

                if missing_texts:
                    if self.model is not None:
                        computed_vectors = self.model.encode(
                            missing_texts,
                            batch_size=min(len(missing_texts), effective_batch_size),
                            show_progress_bar=False,
                            convert_to_numpy=True,
                            normalize_embeddings=True,
                        )
                    else:
                        computed_vectors = np.vstack(
                            [self._generate_fallback_embedding(text) for text in missing_texts]
                        )

                    for local_idx, vector in enumerate(computed_vectors):
                        target_idx = missing_indices[local_idx]
                        paper_id = batch_ids[target_idx]
                        source_text = batch_texts[target_idx]
                        cache_key = self._cache_key(paper_id, source_text)
                        self.embeddings_cache[cache_key] = vector
                        cached_vectors[target_idx] = vector

                for embedding_vector in cached_vectors:
                    embedding = Embedding(
                        vector=np.asarray(embedding_vector, dtype=np.float32),
                        model_name=self.model_name,
                        dimension=self.embedding_dim,
                    )
                    all_embeddings.append(embedding)

                logger.debug(
                    "Generated embeddings for batch %s/%s (cache size: %s)",
                    i // effective_batch_size + 1,
                    total_batches,
                    len(self.embeddings_cache),
                )

                current_memory = self._get_process_memory_bytes()
                if current_memory and current_memory > self.memory_limit_bytes:
                    logger.warning(
                        "Process memory usage (%s MB) exceeded configured limit (%s MB) during embedding generation",
                        round(current_memory / (1024 ** 2), 2),
                        round(self.memory_limit_bytes / (1024 ** 2), 2),
                    )
            
            processing_time = time.time() - start_time
            logger.info(f"Embedding generation completed in {processing_time:.2f}s: "
                       f"{len(all_embeddings)} embeddings, dimension {self.embedding_dim}")
            
            return all_embeddings
            
        except Exception as e:
            raise SemanticAnalysisError(f"Embedding generation failed: {e}")

    def _generate_fallback_embedding(self, text: str) -> np.ndarray:
        """Generate a deterministic local embedding without external models."""
        vector = np.zeros(self.embedding_dim, dtype=np.float32)
        tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())

        if not tokens:
            return vector

        for token in tokens:
            vector[hash(token) % self.embedding_dim] += 1.0

        norm = np.linalg.norm(vector)
        if norm > 0:
            vector /= norm

        return vector
    
    def _build_faiss_index(self, embeddings: List[Embedding]):
        """Build FAISS index for efficient similarity search.
        
        Args:
            embeddings: List of document embeddings.
            
        Returns:
            FAISS index.
        """
        logger.info("Building FAISS index for similarity search")
        
        # Convert embeddings to numpy array
        embedding_matrix = np.vstack([emb.vector for emb in embeddings]).astype(np.float32)
        
        # Create FAISS index
        if faiss is None:
            return embedding_matrix

        if self.device == 'cuda' and faiss.get_num_gpus() > 0:
            # Use GPU index if available
            index = faiss.IndexFlatIP(self.embedding_dim)  # Inner product (cosine similarity for normalized vectors)
            gpu_index = faiss.index_cpu_to_gpu(faiss.StandardGpuResources(), 0, index)
            gpu_index.add(embedding_matrix)
            logger.info("Built GPU FAISS index")
            return gpu_index
        else:
            # Use CPU index
            index = faiss.IndexFlatIP(self.embedding_dim)
            index.add(embedding_matrix)
            logger.info("Built CPU FAISS index")
            return index
    
    def cluster_documents(self, embeddings: List[Embedding]) -> List[SemanticCluster]:
        """Perform semantic clustering using FAISS.
        
        Args:
            embeddings: List of document embeddings.
            
        Returns:
            List of semantic clusters.
            
        Raises:
            SemanticAnalysisError: If clustering fails.
        """
        logger.info(f"Performing semantic clustering on {len(embeddings)} embeddings")
        start_time = time.time()
        
        try:
            if len(embeddings) < 2:
                logger.warning("Cannot cluster with fewer than 2 embeddings")
                return []
            
            # Build FAISS index
            index = self._build_faiss_index(embeddings)
            self.faiss_index = index
            
            # Convert embeddings to matrix
            embedding_matrix = np.vstack([emb.vector for emb in embeddings]).astype(np.float32)
            
            # Perform clustering using similarity threshold
            threshold = self.config.similarity.semantic_threshold
            min_cluster_size = self.config.similarity.min_cluster_size
            
            clusters = self._threshold_based_clustering(
                embedding_matrix, index, threshold, min_cluster_size
            )
            
            processing_time = time.time() - start_time
            logger.info(f"Semantic clustering completed in {processing_time:.2f}s: "
                       f"{len(clusters)} clusters")
            
            return clusters
            
        except Exception as e:
            raise SemanticAnalysisError(f"Semantic clustering failed: {e}")
    
    def _threshold_based_clustering(self, 
                                  embedding_matrix: np.ndarray,
                                  index,
                                  threshold: float,
                                  min_cluster_size: int) -> List[SemanticCluster]:
        """Perform threshold-based clustering using FAISS.
        
        Args:
            embedding_matrix: Matrix of embeddings.
            index: FAISS index.
            threshold: Similarity threshold for clustering.
            min_cluster_size: Minimum cluster size.
            
        Returns:
            List of semantic clusters.
        """
        n_docs = embedding_matrix.shape[0]
        visited = set()
        clusters = []
        
        for i in range(n_docs):
            if i in visited:
                continue
            
            # Find all documents similar to document i
            query_vector = embedding_matrix[i:i+1]
            if faiss is None:
                similarities = np.dot(query_vector, embedding_matrix.T)
                indices = np.argsort(similarities, axis=1)[:, ::-1]
                similarities = np.take_along_axis(similarities, indices, axis=1)
            else:
                similarities, indices = index.search(query_vector, n_docs)
            
            # Get documents above threshold
            similar_docs = []
            for j, (sim, idx) in enumerate(zip(similarities[0], indices[0])):
                if sim >= threshold and idx not in visited:
                    similar_docs.append(idx)
                    visited.add(idx)
            
            # Create cluster if it meets minimum size requirement
            if len(similar_docs) >= min_cluster_size:
                # Calculate cluster centroid
                cluster_embeddings = embedding_matrix[similar_docs]
                centroid = np.mean(cluster_embeddings, axis=0)
                
                # Calculate coherence score (average pairwise similarity)
                coherence_scores = []
                for doc_idx in similar_docs:
                    doc_similarities = np.dot(cluster_embeddings, embedding_matrix[doc_idx])
                    coherence_scores.extend(doc_similarities)
                
                coherence_score = float(np.mean(coherence_scores)) if coherence_scores else 0.0
                
                # Create cluster
                cluster = SemanticCluster(
                    id=f"semantic_cluster_{len(clusters)}",
                    paper_ids=[
                        self._document_ids[idx] if idx < len(self._document_ids) else str(idx)
                        for idx in similar_docs
                    ],
                    centroid_embedding=Embedding(
                        vector=centroid,
                        model_name=self.model_name,
                        dimension=self.embedding_dim
                    ),
                    coherence_score=coherence_score,
                    representative_terms=[]  # Will be filled later if needed
                )
                clusters.append(cluster)
        
        return clusters
    
    def compute_semantic_similarity(self, embeddings: List[Embedding]) -> np.ndarray:
        """Calculate semantic similarity scores.
        
        Args:
            embeddings: List of document embeddings.
            
        Returns:
            Semantic similarity matrix.
            
        Raises:
            SemanticAnalysisError: If similarity computation fails.
        """
        logger.info("Computing semantic similarity matrix")
        start_time = time.time()
        
        try:
            # Convert embeddings to matrix
            embedding_matrix = np.vstack([emb.vector for emb in embeddings])
            
            # Compute cosine similarity (dot product for normalized vectors)
            similarity_matrix = np.dot(embedding_matrix, embedding_matrix.T)
            
            # Ensure diagonal is exactly 1.0
            np.fill_diagonal(similarity_matrix, 1.0)
            
            processing_time = time.time() - start_time
            logger.info(f"Semantic similarity computation completed in {processing_time:.2f}s")
            
            # Log similarity statistics
            upper_triangle = np.triu(similarity_matrix, k=1)
            non_zero_similarities = upper_triangle[upper_triangle > 0]
            
            if len(non_zero_similarities) > 0:
                logger.info(f"Semantic similarity statistics: "
                           f"mean={np.mean(non_zero_similarities):.3f}, "
                           f"std={np.std(non_zero_similarities):.3f}, "
                           f"max={np.max(non_zero_similarities):.3f}")
            
            return similarity_matrix
            
        except Exception as e:
            raise SemanticAnalysisError(f"Semantic similarity computation failed: {e}")
    
    def find_similar_documents(self, 
                             query_embedding: Embedding,
                             k: int = 10,
                             threshold: Optional[float] = None) -> List[tuple]:
        """Find documents similar to a query embedding.
        
        Args:
            query_embedding: Query embedding.
            k: Number of similar documents to return.
            threshold: Optional similarity threshold.
            
        Returns:
            List of (document_index, similarity_score) tuples.
            
        Raises:
            SemanticAnalysisError: If FAISS index is not built.
        """
        if self.faiss_index is None:
            raise SemanticAnalysisError("FAISS index not built. Run cluster_documents first.")
        
        query_vector = query_embedding.vector.reshape(1, -1).astype(np.float32)
        if faiss is None:
            matrix = self.faiss_index
            similarities = np.dot(query_vector, matrix.T)
            indices = np.argsort(similarities, axis=1)[:, ::-1][:, :k]
            similarities = np.take_along_axis(similarities, indices, axis=1)
        else:
            similarities, indices = self.faiss_index.search(query_vector, k)
        
        results = []
        for sim, idx in zip(similarities[0], indices[0]):
            if threshold is None or sim >= threshold:
                results.append((int(idx), float(sim)))
        
        return results
    
    def analyze(self, documents: List[ProcessedDocument]) -> SemanticResults:
        """Perform complete semantic analysis.
        
        Args:
            documents: List of processed documents.
            
        Returns:
            Complete semantic analysis results.
            
        Raises:
            SemanticAnalysisError: If analysis fails.
        """
        logger.info(f"Starting complete semantic analysis for {len(documents)} documents")
        start_time = time.time()
        
        try:
            # Step 1: Generate embeddings
            embeddings = self.generate_embeddings(documents)
            
            # Step 2: Perform clustering
            semantic_clusters = self.cluster_documents(embeddings)
            
            # Step 3: Compute similarity matrix
            semantic_similarity = self.compute_semantic_similarity(embeddings)
            
            # Create results object
            results = SemanticResults(
                embeddings=embeddings,
                semantic_clusters=semantic_clusters,
                semantic_similarity=semantic_similarity,
            )
            
            processing_time = time.time() - start_time
            logger.info(f"Semantic analysis completed in {processing_time:.2f}s")
            
            return results
            
        except Exception as e:
            raise SemanticAnalysisError(f"Semantic analysis failed: {e}")
    
    def get_model_info(self) -> dict:
        """Get information about the loaded model.
        
        Returns:
            Dictionary with model information.
        """
        return {
            "model_name": self.model_name,
            "embedding_dimension": self.embedding_dim,
            "device": self.device,
            "batch_size": self.batch_size,
            "effective_batch_threshold": self.batch_processing_threshold,
            "memory_limit_gb": self.performance_config.memory_limit_gb,
            "max_sequence_length": self.config.models.max_sequence_length,
        }
    
    def get_similarity_statistics(self, similarity_matrix: np.ndarray) -> dict:
        """Get statistics about the semantic similarity matrix.
        
        Args:
            similarity_matrix: Semantic similarity matrix.
            
        Returns:
            Dictionary with similarity statistics.
        """
        # Extract upper triangle (excluding diagonal)
        upper_triangle = np.triu(similarity_matrix, k=1)
        similarities = upper_triangle[upper_triangle > 0]
        
        if len(similarities) == 0:
            return {}
        
        return {
            "mean_similarity": float(np.mean(similarities)),
            "std_similarity": float(np.std(similarities)),
            "min_similarity": float(np.min(similarities)),
            "max_similarity": float(np.max(similarities)),
            "median_similarity": float(np.median(similarities)),
            "num_pairs": len(similarities),
            "high_similarity_pairs": int(np.sum(similarities > 0.8)),
        }
    
    def clear_cache(self) -> None:
        """Clear embeddings cache and FAISS index."""
        self.embeddings_cache.clear()
        self.faiss_index = None
        logger.info("Cleared semantic analyzer cache")
