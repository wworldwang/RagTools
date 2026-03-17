"""
多标准重排序策略
"""

import time
from typing import List, Dict, Any, Callable, Optional
from .rerankers import BaseReranker


class MultiCriteriaReranker(BaseReranker):
    def __init__(
        self,
        criteria: Optional[List[Dict[str, Any]]] = None,
        weights: Optional[List[float]] = None
    ) -> None:
        self.criteria: List[Dict[str, Any]] = criteria or []
        self.weights: List[float] = weights or [1.0] * len(self.criteria)
        
        if len(self.weights) != len(self.criteria):
            raise ValueError("Number of weights must match number of criteria")
        
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]
    
    def add_criterion(
        self,
        name: str,
        scorer: Callable[[str, List[Dict[str, Any]]], List[float]],
        weight: float = 1.0
    ) -> None:
        self.criteria.append({'name': name, 'scorer': scorer})
        self.weights.append(weight)
        
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        if not self.criteria:
            return documents[:top_k]
        
        all_scores: List[List[float]] = []
        for criterion in self.criteria:
            scorer = criterion['scorer']
            scores = scorer(query, documents)
            all_scores.append(scores)
        
        combined_scores = self._combine_scores(all_scores, self.weights)
        
        for doc, score in zip(documents, combined_scores):
            doc['rerank_score'] = score
            doc['criteria_scores'] = {}
            for i, criterion in enumerate(self.criteria):
                doc['criteria_scores'][criterion['name']] = all_scores[i][documents.index(doc)]
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        end_time = time.time()
        self.last_rerank_time = end_time - start_time
        
        return sorted_docs[:top_k]
    
    def _combine_scores(
        self,
        all_scores: List[List[float]],
        weights: List[float]
    ) -> List[float]:
        combined: List[float] = []
        
        for i in range(len(all_scores[0])):
            weighted_sum = 0.0
            for j, scores in enumerate(all_scores):
                weighted_sum += weights[j] * scores[i]
            combined.append(weighted_sum)
        
        return combined
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        if not scores:
            return scores
        
        min_score = min(scores)
        max_score = max(scores)
        score_range = max_score - min_score
        
        if score_range == 0:
            return [0.5] * len(scores)
        
        return [(score - min_score) / score_range for score in scores]
    
    def set_weights(self, weights: List[float]) -> None:
        if len(weights) != len(self.criteria):
            raise ValueError("Number of weights must match number of criteria")
        
        self.weights = weights
        
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]


def create_multi_criteria_reranker(
    criteria_config: List[Dict[str, Any]]
) -> MultiCriteriaReranker:
    reranker = MultiCriteriaReranker()
    
    for config in criteria_config:
        name = config.get('name', 'unnamed')
        criterion_type = config.get('type', 'custom')
        weight = config.get('weight', 1.0)
        
        if criterion_type == 'semantic':
            from .semantic_reranker import SemanticReranker
            semantic_reranker = SemanticReranker(**config.get('params', {}))
            scorer = lambda q, docs, r=semantic_reranker: [r._cosine_similarity(
                r.model.encode([q]), r.model.encode([d['text'] for d in docs])
            )[0][i] for i in range(len(docs))]
        
        elif criterion_type == 'bm25':
            from .rerankers import BM25Reranker
            bm25_reranker = BM25Reranker(**config.get('params', {}))
            scorer = lambda q, docs, r=bm25_reranker: [
                r.rerank(q, [d], 1)[0]['rerank_score'] for d in docs
            ]
        
        elif criterion_type == 'length':
            scorer = lambda q, docs: [len(d['text']) for d in docs]
        
        elif criterion_type == 'freshness':
            scorer = lambda q, docs: [
                d.get('metadata', {}).get('timestamp', 0) for d in docs
            ]
        
        elif criterion_type == 'popularity':
            scorer = lambda q, docs: [
                d.get('metadata', {}).get('views', 0) for d in docs
            ]
        
        else:
            scorer = config.get('scorer', lambda q, docs: [0.5] * len(docs))
        
        reranker.add_criterion(name, scorer, weight)
    
    return reranker
