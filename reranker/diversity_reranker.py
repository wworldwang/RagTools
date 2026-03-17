"""
多样性重排序策略
"""

import time
import numpy as np
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker


class DiversityReranker(BaseReranker):
    def __init__(
        self,
        base_reranker: Optional[BaseReranker] = None,
        lambda_param: float = 0.5
    ) -> None:
        self.base_reranker = base_reranker
        self.lambda_param = lambda_param
        
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            self.vectorizer = TfidfVectorizer()
            self.cosine_similarity = cosine_similarity
        except ImportError:
            raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        if self.base_reranker:
            documents = self.base_reranker.rerank(query, documents, len(documents))
        else:
            for i, doc in enumerate(documents):
                doc['rerank_score'] = 1.0 - (i / len(documents))
        
        texts = [doc['text'] for doc in documents]
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        
        selected_docs = self._mmr_rerank(documents, tfidf_matrix, top_k)
        
        end_time = time.time()
        self.last_rerank_time = end_time - start_time
        
        return selected_docs
    
    def _mmr_rerank(
        self,
        documents: List[Dict[str, Any]],
        tfidf_matrix: Any,
        k: int
    ) -> List[Dict[str, Any]]:
        selected_indices: List[int] = []
        remaining_indices = list(range(len(documents)))
        
        first_idx = max(remaining_indices, key=lambda i: documents[i]['rerank_score'])
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)
        
        while len(selected_indices) < k and remaining_indices:
            best_idx: Optional[int] = None
            best_score = -float('inf')
            
            for idx in remaining_indices:
                relevance = documents[idx]['rerank_score']
                
                max_similarity = 0.0
                for selected_idx in selected_indices:
                    similarity = self.cosine_similarity(
                        tfidf_matrix[idx:idx+1], 
                        tfidf_matrix[selected_idx:selected_idx+1]
                    )[0][0]
                    max_similarity = max(max_similarity, similarity)
                
                mmr_score = self.lambda_param * relevance - (1 - self.lambda_param) * max_similarity
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            
            if best_idx is not None:
                selected_indices.append(best_idx)
                remaining_indices.remove(best_idx)
        
        return [documents[i] for i in selected_indices]
    
    def _compute_diversity_score(
        self,
        documents: List[Dict[str, Any]],
        tfidf_matrix: Any
    ) -> float:
        if len(documents) < 2:
            return 0.0
        
        similarities: List[float] = []
        for i in range(len(documents)):
            for j in range(i + 1, len(documents)):
                sim = self.cosine_similarity(
                    tfidf_matrix[i:i+1], 
                    tfidf_matrix[j:j+1]
                )[0][0]
                similarities.append(sim)
        
        return 1.0 - np.mean(similarities)
