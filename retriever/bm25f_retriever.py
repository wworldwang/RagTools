from typing import List, Dict, Any, Optional
import math
from .retrievers import BaseRetriever


class BM25FRetriever(BaseRetriever):
    def __init__(
        self,
        k1: float = 1.2,
        b: float = 0.75,
        field_weights: Optional[Dict[str, float]] = None
    ) -> None:
        super().__init__()
        self.k1 = k1
        self.b = b
        self.field_weights: Dict[str, float] = field_weights or {'content': 1.0}
        self.documents: List[Dict[str, Any]] = []
        self.doc_lengths: Dict[int, int] = {}
        self.field_lengths: Dict[int, Dict[str, int]] = {}
        self.inverted_index: Dict[str, Dict[int, Dict[str, int]]] = {}
        self.avg_doc_length: float = 0.0
    
    def add_documents(self, documents: List[Dict[str, Any]]) -> None:
        self.documents.extend(documents)
        
        for doc_id, doc in enumerate(self.documents):
            total_length = 0
            field_lengths: Dict[str, int] = {}
            
            for field, weight in self.field_weights.items():
                if field in doc:
                    text = doc[field]
                    tokens = self._tokenize(text)
                    field_length = len(tokens)
                    field_lengths[field] = field_length
                    total_length += field_length
                    
                    for token in tokens:
                        if token not in self.inverted_index:
                            self.inverted_index[token] = {}
                        if doc_id not in self.inverted_index[token]:
                            self.inverted_index[token][doc_id] = {}
                        if field not in self.inverted_index[token][doc_id]:
                            self.inverted_index[token][doc_id][field] = 0
                        self.inverted_index[token][doc_id][field] += 1
            
            self.doc_lengths[doc_id] = total_length
            self.field_lengths[doc_id] = field_lengths
        
        if self.doc_lengths:
            self.avg_doc_length = sum(self.doc_lengths.values()) / len(self.doc_lengths)
    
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
        
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []
        
        doc_scores: Dict[int, float] = {}
        
        for doc_id in range(len(self.documents)):
            score = 0.0
            
            for token in query_tokens:
                if token in self.inverted_index:
                    df = len(self.inverted_index[token])
                    idf = math.log((len(self.documents) - df + 0.5) / (df + 0.5) + 1.0)
                    
                    if doc_id in self.inverted_index[token]:
                        field_tfs = self.inverted_index[token][doc_id]
                        token_score = 0.0
                        
                        for field, tf in field_tfs.items():
                            if field in self.field_weights:
                                weight = self.field_weights[field]
                                field_length = self.field_lengths.get(doc_id, {}).get(field, 0)
                                doc_length = self.doc_lengths.get(doc_id, 0)
                                
                                if doc_length > 0:
                                    field_score = self._calculate_field_score(tf, doc_length, field_length, idf)
                                    token_score += weight * field_score
                        
                        score += token_score
            
            if score > 0:
                doc_scores[doc_id] = score
        
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        results: List[Dict[str, Any]] = []
        for doc_id, score in sorted_docs:
            if doc_id < len(self.documents):
                result: Dict[str, Any] = {
                    'id': str(doc_id),
                    'score': score,
                    'metadata': self.documents[doc_id]
                }
                text_parts: List[str] = []
                for field in self.field_weights:
                    if field in self.documents[doc_id]:
                        text_parts.append(self.documents[doc_id][field])
                result['text'] = ' '.join(text_parts)
                results.append(result)
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        return results
    
    def _calculate_field_score(
        self,
        tf: int,
        doc_length: int,
        field_length: int,
        idf: float
    ) -> float:
        field_norm = 1.0 - self.b + self.b * (field_length / max(self.avg_doc_length, 1))
        
        numerator = tf * (self.k1 + 1)
        denominator = tf + self.k1 * field_norm
        
        return idf * (numerator / denominator)
    
    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()
    
    def clear_index(self) -> None:
        self.documents = []
        self.doc_lengths = {}
        self.field_lengths = {}
        self.inverted_index = {}
        self.avg_doc_length = 0.0
