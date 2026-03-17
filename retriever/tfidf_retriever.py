import time
from typing import List, Dict, Any, Optional, TYPE_CHECKING
import numpy as np
from .retrievers import BaseRetriever

if TYPE_CHECKING:
    from scipy.sparse import csr_matrix


class TFIDFRetriever(BaseRetriever):
    def __init__(
        self,
        documents: Optional[List[Dict[str, Any]]] = None
    ) -> None:
        self.documents: List[Dict[str, Any]] = documents or []
        self.vectorizer: Optional[Any] = None
        self.tfidf_matrix: Optional['csr_matrix'] = None
        self._initialize_tfidf()
    
    def _initialize_tfidf(self) -> None:
        if not self.documents:
            return
        
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer()
            texts = [doc['text'] for doc in self.documents]
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        except ImportError:
            raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        self.documents.extend(documents)
        self._initialize_tfidf()
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        if not self.vectorizer or self.tfidf_matrix is None:
            return []
        
        query_vector = self.vectorizer.transform([query])
        
        similarities = np.dot(self.tfidf_matrix.toarray(), query_vector.toarray().T).flatten()
        
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results: List[Dict[str, Any]] = []
        for idx in top_indices:
            if idx < len(self.documents):
                doc = self.documents[idx].copy()
                doc['score'] = float(similarities[idx])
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
