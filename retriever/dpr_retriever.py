from typing import List, Dict, Any, Optional, TYPE_CHECKING
from .retrievers import BaseRetriever

if TYPE_CHECKING:
    from embedding import BaseEmbedder
    from vector import BaseVectorStore


class DPRRetriever(BaseRetriever):
    def __init__(
        self,
        query_embedder: 'BaseEmbedder',
        passage_embedder: 'BaseEmbedder',
        vector_store: 'BaseVectorStore'
    ) -> None:
        super().__init__()
        self.query_embedder = query_embedder
        self.passage_embedder = passage_embedder
        self.vector_store = vector_store
    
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
        
        query_embedding = self.query_embedder.embed(query)
        
        results = self.vector_store.search(query_embedding, top_k)
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        return results
    
    def add_passages(
        self,
        passages: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None
    ) -> List[str]:
        if metadatas is None:
            metadatas = [{} for _ in passages]
        
        embeddings: List[Any] = []
        for passage in passages:
            embedding = self.passage_embedder.embed(passage)
            embeddings.append(embedding)
        
        ids = self.vector_store.add(passages, embeddings, metadatas)
        return ids
    
    def batch_retrieve(
        self,
        queries: List[str],
        top_k: int = 5
    ) -> List[List[Dict[str, Any]]]:
        results: List[List[Dict[str, Any]]] = []
        for query in queries:
            result = self.retrieve(query, top_k)
            results.append(result)
        return results
