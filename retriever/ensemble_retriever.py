"""
集成检索器
"""

import time
from typing import List, Dict, Any
from .retrievers import BaseRetriever

class EnsembleRetriever(BaseRetriever):
    """
    集成检索器，使用多个检索器的集成结果
    """
    def __init__(self, retrievers: List[BaseRetriever] = None, 
                 ensemble_method: str = 'voting', weights: List[float] = None):
        """
        初始化集成检索器
        
        Args:
            retrievers: 检索器列表
            ensemble_method: 集成方法（voting: 投票, average: 平均, max: 最大值）
            weights: 权重列表
        """
        self.retrievers = retrievers or []
        self.ensemble_method = ensemble_method
        self.weights = weights or [1.0] * len(self.retrievers)
        
        # 验证权重
        if len(self.weights) != len(self.retrievers):
            raise ValueError("Number of weights must match number of retrievers")
        
        # 归一化权重
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]
    
    def add_retriever(self, retriever: BaseRetriever, weight: float = 1.0):
        """
        添加检索器
        
        Args:
            retriever: 检索器
            weight: 权重
        """
        self.retrievers.append(retriever)
        self.weights.append(weight)
        
        # 重新归一化权重
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用集成方法检索文档
        
        Args:
            query: 查询文本
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表
        """
        start_time = time.time()
        
        if not self.retrievers:
            return []
        
        # 从所有检索器获取结果
        all_results = []
        for retriever in self.retrievers:
            results = retriever.retrieve(query, top_k, **kwargs)
            all_results.append(results)
        
        # 集成结果
        if self.ensemble_method == 'voting':
            ensemble_results = self._voting_ensemble(all_results)
        elif self.ensemble_method == 'average':
            ensemble_results = self._average_ensemble(all_results)
        elif self.ensemble_method == 'max':
            ensemble_results = self._max_ensemble(all_results)
        else:
            ensemble_results = self._voting_ensemble(all_results)
        
        end_time = time.time()
        self.last_retrieve_time = end_time - start_time
        
        return ensemble_results[:top_k]
    
    def _voting_ensemble(self, all_results: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        投票集成
        
        Args:
            all_results: 所有检索器的结果
            
        Returns:
            集成后的结果
        """
        doc_votes = {}
        
        for i, results in enumerate(all_results):
            weight = self.weights[i]
            for doc in results:
                doc_id = doc['id']
                if doc_id not in doc_votes:
                    doc_votes[doc_id] = {
                        'votes': 0.0,
                        'text': doc['text'],
                        'metadata': doc['metadata']
                    }
                doc_votes[doc_id]['votes'] += weight
        
        # 排序
        ensemble_results = []
        for doc_id, data in doc_votes.items():
            ensemble_results.append({
                'id': doc_id,
                'text': data['text'],
                'score': data['votes'],
                'metadata': data['metadata']
            })
        
        return sorted(ensemble_results, key=lambda x: x['score'], reverse=True)
    
    def _average_ensemble(self, all_results: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        平均集成
        
        Args:
            all_results: 所有检索器的结果
            
        Returns:
            集成后的结果
        """
        doc_scores = {}
        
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
        
        # 排序
        ensemble_results = []
        for doc_id, data in doc_scores.items():
            ensemble_results.append({
                'id': doc_id,
                'text': data['text'],
                'score': data['score'],
                'metadata': data['metadata']
            })
        
        return sorted(ensemble_results, key=lambda x: x['score'], reverse=True)
    
    def _max_ensemble(self, all_results: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        最大值集成
        
        Args:
            all_results: 所有检索器的结果
            
        Returns:
            集成后的结果
        """
        doc_max_scores = {}
        
        for results in all_results:
            for doc in results:
                doc_id = doc['id']
                if doc_id not in doc_max_scores:
                    doc_max_scores[doc_id] = {
                        'score': doc['score'],
                        'text': doc['text'],
                        'metadata': doc['metadata']
                    }
                else:
                    doc_max_scores[doc_id]['score'] = max(doc_max_scores[doc_id]['score'], doc['score'])
        
        # 排序
        ensemble_results = []
        for doc_id, data in doc_max_scores.items():
            ensemble_results.append({
                'id': doc_id,
                'text': data['text'],
                'score': data['score'],
                'metadata': data['metadata']
            })
        
        return sorted(ensemble_results, key=lambda x: x['score'], reverse=True)
    
    def batch_retrieve(self, queries: List[str], top_k: int = 5) -> List[List[Dict[str, Any]]]:
        """
        批量检索
        
        Args:
            queries: 查询列表
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表的列表
        """
        results = []
        for query in queries:
            result = self.retrieve(query, top_k)
            results.append(result)
        return results
