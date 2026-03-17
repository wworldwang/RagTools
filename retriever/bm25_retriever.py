import time
from typing import List, Dict, Any, Optional
from .retrievers import BaseRetriever


class BM25Retriever(BaseRetriever):
    def __init__(
        self,
        documents: Optional[List[Dict[str, Any]]] = None,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25
    ) -> None:
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.documents: List[Dict[str, Any]] = documents or []
        self.bm25: Optional[Any] = None
        self._initialize_bm25()
    
    def _initialize_bm25(self) -> None:
        if not self.documents:
            return
        
        try:
            from rank_bm25 import BM25Okapi
            tokenized_docs = [doc['text'].split() for doc in self.documents]
            self.bm25 = BM25Okapi(tokenized_docs, k1=self.k1, b=self.b, epsilon=self.epsilon)
        except ImportError:
            raise ImportError("Please install rank-bm25: pip install rank-bm25")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        self.documents.extend(documents)
        self._initialize_bm25()
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        if not self.bm25:
            return []
        
        tokenized_query = query.split()
        
        scores = self.bm25.get_scores(tokenized_query)
        
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            if idx < len(self.documents):
                doc = self.documents[idx].copy()
                doc['score'] = float(scores[idx])
                results.append(doc)
        
        end_time = time.time()
        self.last_retrieve_time = end_time - start_time
        
        return results
    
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
