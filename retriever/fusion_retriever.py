import time
from typing import List, Dict, Any, Optional
from .retrievers import BaseRetriever


class FusionRetriever(BaseRetriever):
    def __init__(
        self,
        retrievers: Optional[List[BaseRetriever]] = None,
        weights: Optional[List[float]] = None,
        fusion_method: str = 'rrf'
    ) -> None:
        self.retrievers: List[BaseRetriever] = retrievers or []
        self.weights: List[float] = weights or [1.0] * len(self.retrievers)
        self.fusion_method = fusion_method
        
        if len(self.weights) != len(self.retrievers):
            raise ValueError("Number of weights must match number of retrievers")
        
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]
    
    def add_retriever(
        self,
        retriever: BaseRetriever,
        weight: float = 1.0
    ) -> None:
        self.retrievers.append(retriever)
        self.weights.append(weight)
        
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        if not self.retrievers:
            return []
        
        all_results: List[List[Dict[str, Any]]] = []
        for retriever in self.retrievers:
            results = retriever.retrieve(query, top_k * 2, **kwargs)
            all_results.append(results)
        
        if self.fusion_method == 'rrf':
            fused_results = self._reciprocal_rank_fusion(all_results)
        elif self.fusion_method == 'weighted':
            fused_results = self._weighted_fusion(all_results)
        else:
            fused_results = self._simple_fusion(all_results)
        
        end_time = time.time()
        self.last_retrieve_time = end_time - start_time
        
        return fused_results[:top_k]
    
    def _reciprocal_rank_fusion(
        self,
        all_results: List[List[Dict[str, Any]]],
        k: int = 60
    ) -> List[Dict[str, Any]]:
        doc_scores: Dict[str, Dict[str, Any]] = {}
        
        for i, results in enumerate(all_results):
            weight = self.weights[i]
            for rank, doc in enumerate(results):
                doc_id = doc['id']
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {
                        'score': 0.0,
                        'text': doc['text'],
                        'metadata': doc['metadata']
                    }
                doc_scores[doc_id]['score'] += weight * (1.0 / (k + rank + 1))
        
        fused_results: List[Dict[str, Any]] = []
        for doc_id, data in doc_scores.items():
            fused_results.append({
                'id': doc_id,
                'text': data['text'],
                'score': data['score'],
                'metadata': data['metadata']
            })
        
        return sorted(fused_results, key=lambda x: x['score'], reverse=True)
    
    def _weighted_fusion(
        self,
        all_results: List[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        doc_scores: Dict[str, Dict[str, Any]] = {}
        
        for i, results in enumerate(all_results):
            weight = self.weights[i]
            for doc in results:
                doc_id = doc['id']
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {
                        'score': 0.0,
                        'text': doc['text'],
                        'metadata': doc['metadata']
                    }
                doc_scores[doc_id]['score'] += weight * doc['score']
        
        fused_results: List[Dict[str, Any]] = []
        for doc_id, data in doc_scores.items():
            fused_results.append({
                'id': doc_id,
                'text': data['text'],
                'score': data['score'],
                'metadata': data['metadata']
            })
        
        return sorted(fused_results, key=lambda x: x['score'], reverse=True)
    
    def _simple_fusion(
        self,
        all_results: List[List[Dict[str, Any]]]
    ) -> List[Dict[str, Any]]:
        doc_votes: Dict[str, Dict[str, Any]] = {}
        
        for results in all_results:
            for doc in results:
                doc_id = doc['id']
                if doc_id not in doc_votes:
                    doc_votes[doc_id] = {
                        'votes': 0,
                        'text': doc['text'],
                        'metadata': doc['metadata']
                    }
                doc_votes[doc_id]['votes'] += 1
        
        fused_results: List[Dict[str, Any]] = []
        for doc_id, data in doc_votes.items():
            fused_results.append({
                'id': doc_id,
                'text': data['text'],
                'score': data['votes'],
                'metadata': data['metadata']
            })
        
        return sorted(fused_results, key=lambda x: x['score'], reverse=True)
