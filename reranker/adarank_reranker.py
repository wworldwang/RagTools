from abc import ABC
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker
import time
import numpy as np


class AdaRankReranker(BaseReranker, ABC):
    def __init__(
        self,
        feature_extractors: Optional[List[Any]] = None,
        max_iterations: int = 100,
        learning_rate: float = 0.01
    ) -> None:
        super().__init__()
        self.feature_extractors = feature_extractors or []
        self.max_iterations = max_iterations
        self.learning_rate = learning_rate
        self.weights: Optional[np.ndarray] = None
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        features = self._extract_features(query, documents)
        
        if self.weights is None or len(self.weights) != features.shape[1]:
            self.weights = self._learn_weights(features)
        
        scores = np.dot(features, self.weights)
        
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]
    
    def _extract_features(
        self,
        query: str,
        documents: List[Dict[str, Any]]
    ) -> np.ndarray:
        features: List[List[float]] = []
        
        for doc in documents:
            doc_features: List[float] = []
            
            query_words = set(query.lower().split())
            doc_words = set(doc['text'].lower().split())
            word_overlap = len(query_words.intersection(doc_words)) / len(query_words) if query_words else 0
            doc_features.append(word_overlap)
            
            doc_length = len(doc['text'])
            doc_features.append(float(doc_length))
            
            if 'metadata' in doc and 'position' in doc['metadata']:
                position = doc['metadata']['position']
                doc_features.append(1.0 / (position + 1))
            else:
                doc_features.append(0.5)
            
            for extractor in self.feature_extractors:
                feature = extractor.extract(query, doc)
                doc_features.append(feature)
            
            features.append(doc_features)
        
        return np.array(features)
    
    def _learn_weights(self, features: np.ndarray) -> np.ndarray:
        num_features = features.shape[1]
        weights = np.ones(num_features) / num_features
        
        for _ in range(self.max_iterations):
            scores = np.dot(features, weights)
            ranks = np.argsort(-scores)
            
            gradient = np.zeros(num_features)
            for i in range(len(ranks)):
                for j in range(i+1, len(ranks)):
                    if i < j:
                        feature_diff = features[ranks[i]] - features[ranks[j]]
                        gradient += feature_diff
            
            weights += self.learning_rate * gradient
            weights = np.maximum(0, weights)
            if np.sum(weights) > 0:
                weights /= np.sum(weights)
        
        return weights