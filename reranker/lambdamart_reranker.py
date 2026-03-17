from abc import ABC
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker
import time
import numpy as np


class LambdaMART_Reranker(BaseReranker, ABC):
    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: int = 5,
        learning_rate: float = 0.1
    ) -> None:
        super().__init__()
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.trees: List[Any] = []
        
        try:
            from sklearn.tree import DecisionTreeRegressor
            self.DecisionTreeRegressor = DecisionTreeRegressor
        except ImportError:
            raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        features = self._extract_features(query, documents)
        
        if not self.trees:
            self._train(features)
        
        scores = self._predict(features)
        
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
            
            bm25_score = self._calculate_bm25(query, doc['text'])
            doc_features.append(bm25_score)
            
            features.append(doc_features)
        
        return np.array(features)
    
    def _calculate_bm25(
        self,
        query: str,
        document: str,
        k1: float = 1.5,
        b: float = 0.75
    ) -> float:
        query_terms = query.lower().split()
        doc_terms = document.lower().split()
        doc_length = len(doc_terms)
        avg_doc_length = doc_length
        
        score = 0.0
        for term in query_terms:
            term_freq = doc_terms.count(term)
            if term_freq > 0:
                idf = 1.0
                numerator = term_freq * (k1 + 1)
                denominator = term_freq + k1 * (1 - b + b * doc_length / avg_doc_length)
                score += idf * numerator / denominator
        
        return score
    
    def _train(self, features: np.ndarray) -> None:
        scores = np.zeros(len(features))
        
        for _ in range(self.n_estimators):
            lambda_grad = self._calculate_lambda(features, scores)
            
            tree = self.DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(features, lambda_grad)
            
            tree_predictions = tree.predict(features)
            scores += self.learning_rate * tree_predictions
            
            self.trees.append(tree)
    
    def _calculate_lambda(
        self,
        features: np.ndarray,
        scores: np.ndarray
    ) -> np.ndarray:
        lambda_grad = np.zeros(len(scores))
        
        for i in range(len(scores)):
            for j in range(i+1, len(scores)):
                if i < j:
                    diff = scores[i] - scores[j]
                    lambda_ij = 1.0 / (1.0 + np.exp(diff))
                    lambda_grad[i] += lambda_ij
                    lambda_grad[j] -= lambda_ij
        
        return lambda_grad
    
    def _predict(self, features: np.ndarray) -> np.ndarray:
        scores = np.zeros(len(features))
        
        for tree in self.trees:
            scores += self.learning_rate * tree.predict(features)
        
        return scores