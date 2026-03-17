from typing import List, Dict, Any, TYPE_CHECKING
from .retrievers import BaseRetriever

if TYPE_CHECKING:
    from embedding import BaseEmbedder
    from vector import BaseVectorStore


class CrossEncoderRetriever(BaseRetriever):
    def __init__(
        self,
        retriever: BaseRetriever,
        cross_encoder: Any,
        top_k: int = 5,
        rerank_top_k: int = 20
    ) -> None:
        super().__init__()
        self.retriever = retriever
        self.cross_encoder = cross_encoder
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
    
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
        
        candidates = self.retriever.retrieve(query, top_k=self.rerank_top_k, **kwargs)
        
        if not candidates:
            return []
        
        reranked_candidates = self._rerank(query, candidates)
        
        results = reranked_candidates[:top_k]
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        return results
    
    def _rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        pairs: List[List[str]] = []
        for candidate in candidates:
            doc_text = candidate['text']
            pairs.append([query, doc_text])
        
        try:
            scores = self.cross_encoder.predict(pairs)
        except Exception as e:
            scores = [candidate.get('score', 0.0) for candidate in candidates]
        
        for i, score in enumerate(scores):
            candidates[i]['score'] = float(score)
        
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        return candidates
    
    def enable_cache(self) -> None:
        super().enable_cache()
        if hasattr(self.retriever, 'enable_cache'):
            self.retriever.enable_cache()
    
    def disable_cache(self) -> None:
        super().disable_cache()
        if hasattr(self.retriever, 'disable_cache'):
            self.retriever.disable_cache()
    
    def clear_cache(self) -> None:
        super().clear_cache()
        if hasattr(self.retriever, 'clear_cache'):
            self.retriever.clear_cache()
