"""
融合检索器
"""

import time
from typing import List, Dict, Any
from .retrievers import BaseRetriever

class FusionRetriever(BaseRetriever):
    """
    融合检索器，结合多个检索器的结果
    """
    def __init__(self, retrievers: List[BaseRetriever] = None, weights: List[float] = None, 
                 fusion_method: str = 'rrf'):
        """
        初始化融合检索器
        
        Args:
            retrievers: 检索器列表
            weights: 权重列表
            fusion_method: 融合方法（rrf: Reciprocal Rank Fusion, weighted: 加权平均）
        """
        self.retrievers = retrievers or []
        self.weights = weights or [1.0] * len(self.retrievers)
        self.fusion_method = fusion_method
        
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
        使用融合方法检索文档
        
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
            results = retriever.retrieve(query, top_k * 2, **kwargs)
            all_results.append(results)
        
        # 融合结果
        if self.fusion_method == 'rrf':
            fused_results = self._reciprocal_rank_fusion(all_results)
        elif self.fusion_method == 'weighted':
            fused_results = self._weighted_fusion(all_results)
        else:
            fused_results = self._simple_fusion(all_results)
        
        end_time = time.time()
        self.last_retrieve_time = end_time - start_time
        
        return fused_results[:top_k]
    
    def _reciprocal_rank_fusion(self, all_results: List[List[Dict[str, Any]]], k: int = 60) -> List[Dict[str, Any]]:
        """
        Reciprocal Rank Fusion (RRF)算法
        
        Args:
            all_results: 所有检索器的结果
            k: RRF常数
            
        Returns:
            融合后的结果
        """
        doc_scores = {}
        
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
                # RRF公式: 1 / (k + rank)
                doc_scores[doc_id]['score'] += weight * (1.0 / (k + rank + 1))
        
        # 排序
        fused_results = []
        for doc_id, data in doc_scores.items():
            fused_results.append({
                'id': doc_id,
                'text': data['text'],
                'score': data['score'],
                'metadata': data['metadata']
            })
        
        return sorted(fused_results, key=lambda x: x['score'], reverse=True)
    
    def _weighted_fusion(self, all_results: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        加权融合
        
        Args:
            all_results: 所有检索器的结果
            
        Returns:
            融合后的结果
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
        fused_results = []
        for doc_id, data in doc_scores.items():
            fused_results.append({
                'id': doc_id,
                'text': data['text'],
                'score': data['score'],
                'metadata': data['metadata']
            })
        
        return sorted(fused_results, key=lambda x: x['score'], reverse=True)
    
    def _simple_fusion(self, all_results: List[List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        """
        简单融合（投票）
        
        Args:
            all_results: 所有检索器的结果
            
        Returns:
            融合后的结果
        """
        doc_votes = {}
        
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
        
        # 排序
        fused_results = []
        for doc_id, data in doc_votes.items():
            fused_results.append({
                'id': doc_id,
                'text': data['text'],
                'score': data['votes'],
                'metadata': data['metadata']
            })
        
        return sorted(fused_results, key=lambda x: x['score'], reverse=True)
