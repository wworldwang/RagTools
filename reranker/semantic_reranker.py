"""
语义重排序策略
"""

import time
import numpy as np
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker


class SemanticReranker(BaseReranker):
    def __init__(
        self,
        model_name: str = 'all-MiniLM-L6-v2',
        device: Optional[str] = None
    ) -> None:
        self.model_name = model_name
        self.device = device if device else ('cuda' if self._check_cuda() else 'cpu')
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name, device=self.device)
        except ImportError:
            raise ImportError("Please install sentence-transformers: pip install sentence-transformers")
    
    def _check_cuda(self) -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        
        doc_texts = [doc['text'] for doc in documents]
        doc_embeddings = self.model.encode(doc_texts, convert_to_numpy=True)
        
        similarities = self._cosine_similarity(query_embedding, doc_embeddings)
        
        for doc, score in zip(documents, similarities):
            doc['rerank_score'] = float(score)
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        end_time = time.time()
        self.last_rerank_time = end_time - start_time
        
        return sorted_docs[:top_k]
    
    def _cosine_similarity(
        self,
        query_embedding: np.ndarray,
        doc_embeddings: np.ndarray
    ) -> np.ndarray:
        query_norm = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        doc_norm = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
        
        similarities = np.dot(doc_norm, query_norm.T).flatten()
        
        return similarities
    
    def _euclidean_similarity(
        self,
        query_embedding: np.ndarray,
        doc_embeddings: np.ndarray
    ) -> np.ndarray:
        distances = np.linalg.norm(doc_embeddings - query_embedding, axis=1)
        
        max_distance = np.max(distances)
        similarities = 1.0 - (distances / max_distance) if max_distance > 0 else np.ones_like(distances)
        
        return similarities
    
    def _dot_product_similarity(
        self,
        query_embedding: np.ndarray,
        doc_embeddings: np.ndarray
    ) -> np.ndarray:
        similarities = np.dot(doc_embeddings, query_embedding.T).flatten()
        
        return similarities
    
    def batch_rerank(
        self,
        queries: List[str],
        documents_list: List[List[Dict[str, Any]]],
        top_k: int = 5
    ) -> List[List[Dict[str, Any]]]:
        results: List[List[Dict[str, Any]]] = []
        
        for query, documents in zip(queries, documents_list):
            result = self.rerank(query, documents, top_k)
            results.append(result)
        
        return results
