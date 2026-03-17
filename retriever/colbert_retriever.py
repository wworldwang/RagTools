from typing import List, Dict, Any, TYPE_CHECKING
import numpy as np
from .retrievers import BaseRetriever

if TYPE_CHECKING:
    from embedding import BaseEmbedder
    from vector import BaseVectorStore


class ColBERTRetriever(BaseRetriever):
    def __init__(
        self,
        embedder: 'BaseEmbedder',
        vector_store: 'BaseVectorStore',
        max_doc_length: int = 128
    ) -> None:
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.max_doc_length = max_doc_length
    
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
        candidate_docs = self.vector_store.search(query_embedding, top_k * 2)
        
        if not candidate_docs:
            return []
        
        scored_docs: List[Dict[str, Any]] = []
        
        for doc in candidate_docs:
            colbert_score = self._compute_late_interaction_score(query, doc['text'])
            
            doc_with_score = doc.copy()
            doc_with_score['score'] = colbert_score
            scored_docs.append(doc_with_score)
        
        scored_docs.sort(key=lambda x: x['score'], reverse=True)
        results = scored_docs[:top_k]
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        return results
    
    def _compute_late_interaction_score(
        self,
        query: str,
        document: str
    ) -> float:
        query_tokens = self._tokenize(query)
        doc_tokens = self._tokenize(document)
        
        query_embeddings: List[np.ndarray] = []
        for token in query_tokens:
            if token.strip():
                embedding = self.embedder.embed(token)
                query_embeddings.append(embedding)
        
        doc_embeddings: List[np.ndarray] = []
        for token in doc_tokens[:self.max_doc_length]:
            if token.strip():
                embedding = self.embedder.embed(token)
                doc_embeddings.append(embedding)
        
        if not query_embeddings or not doc_embeddings:
            return 0.0
        
        query_embeddings_arr = np.array(query_embeddings)
        doc_embeddings_arr = np.array(doc_embeddings)
        
        similarities: List[float] = []
        for q_emb in query_embeddings_arr:
            doc_sims = self._compute_token_similarity(q_emb, doc_embeddings_arr)
            max_sim = np.max(doc_sims)
            similarities.append(float(max_sim))
        
        avg_score = np.mean(similarities)
        return float(avg_score)
    
    def _tokenize(self, text: str) -> List[str]:
        return text.split()
    
    def _compute_token_similarity(
        self,
        q_emb: np.ndarray,
        doc_embeddings: np.ndarray
    ) -> np.ndarray:
        dot_products = np.dot(doc_embeddings, q_emb)
        q_norm = np.linalg.norm(q_emb)
        doc_norms = np.linalg.norm(doc_embeddings, axis=1)
        
        with np.errstate(divide='ignore', invalid='ignore'):
            similarities = dot_products / (q_norm * doc_norms)
            similarities[np.isnan(similarities)] = 0.0
        
        return similarities
