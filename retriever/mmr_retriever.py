from typing import List, Dict, Any, Optional, TYPE_CHECKING
import numpy as np
from .retrievers import BaseRetriever

if TYPE_CHECKING:
    from embedding import BaseEmbedder
    from vector import BaseVectorStore


class MMRRetriever(BaseRetriever):
    def __init__(
        self,
        embedder: 'BaseEmbedder',
        vector_store: 'BaseVectorStore',
        lambda_param: float = 0.5
    ) -> None:
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.lambda_param = lambda_param
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        query_embedding = self.embedder.embed(query)
        candidate_docs = self.vector_store.search(query_embedding, top_k * 3)
        
        if not candidate_docs:
            return []
        
        doc_texts = [doc['text'] for doc in candidate_docs]
        doc_embeddings = [self.embedder.embed(text) for text in doc_texts]
        doc_embeddings = np.array(doc_embeddings)
        query_embedding = np.array(query_embedding)
        
        relevance_scores = self._compute_similarity(query_embedding, doc_embeddings)
        
        selected_docs: List[Dict[str, Any]] = []
        selected_indices: List[int] = []
        
        first_idx = int(np.argmax(relevance_scores))
        selected_indices.append(first_idx)
        selected_docs.append(candidate_docs[first_idx])
        
        while len(selected_docs) < top_k and len(selected_indices) < len(candidate_docs):
            mmr_scores: List[tuple] = []
            
            for i in range(len(candidate_docs)):
                if i not in selected_indices:
                    rel_score = relevance_scores[i]
                    
                    if selected_indices:
                        diversity_scores: List[float] = []
                        for j in selected_indices:
                            sim = self._compute_similarity(
                                doc_embeddings[i],
                                doc_embeddings[j]
                            )
                            diversity_scores.append(float(sim))
                        diversity_score = min(diversity_scores)
                    else:
                        diversity_score = 0.0
                    
                    mmr_score = self.lambda_param * rel_score - (1 - self.lambda_param) * diversity_score
                    mmr_scores.append((i, mmr_score))
            
            if mmr_scores:
                best_idx, _ = max(mmr_scores, key=lambda x: x[1])
                selected_indices.append(best_idx)
                selected_docs.append(candidate_docs[best_idx])
            else:
                break
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = selected_docs
        
        return selected_docs
    
    def _compute_similarity(
        self,
        vec1: np.ndarray,
        vec2: np.ndarray
    ) -> Any:
        if vec1.ndim == 1 and vec2.ndim == 1:
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return dot_product / (norm1 * norm2)
        elif vec1.ndim == 1 and vec2.ndim == 2:
            dot_products = np.dot(vec2, vec1)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2, axis=1)
            
            with np.errstate(divide='ignore', invalid='ignore'):
                similarities = dot_products / (norm1 * norm2)
                similarities[np.isnan(similarities)] = 0.0
            
            return similarities
        else:
            return 0.0
    
    def set_lambda(self, lambda_param: float) -> None:
        if 0 <= lambda_param <= 1:
            self.lambda_param = lambda_param
        else:
            raise ValueError("lambda_param must be between 0 and 1")
