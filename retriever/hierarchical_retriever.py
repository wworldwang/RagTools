"""
层次化检索器
"""

import time
from typing import List, Dict, Any
from .retrievers import BaseRetriever

class HierarchicalRetriever(BaseRetriever):
    """
    层次化检索器，支持多层级文档检索
    """
    def __init__(self, level_retrievers: List[BaseRetriever] = None, 
                 level_weights: List[float] = None):
        """
        初始化层次化检索器
        
        Args:
            level_retrievers: 各层级的检索器列表
            level_weights: 各层级的权重
        """
        self.level_retrievers = level_retrievers or []
        self.level_weights = level_weights or [1.0] * len(self.level_retrievers)
        
        # 验证权重
        if len(self.level_weights) != len(self.level_retrievers):
            raise ValueError("Number of weights must match number of level retrievers")
        
        # 归一化权重
        total_weight = sum(self.level_weights)
        if total_weight > 0:
            self.level_weights = [w / total_weight for w in self.level_weights]
    
    def add_level(self, retriever: BaseRetriever, weight: float = 1.0):
        """
        添加层级检索器
        
        Args:
            retriever: 检索器
            weight: 权重
        """
        self.level_retrievers.append(retriever)
        self.level_weights.append(weight)
        
        # 重新归一化权重
        total_weight = sum(self.level_weights)
        if total_weight > 0:
            self.level_weights = [w / total_weight for w in self.level_weights]
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        层次化检索文档
        
        Args:
            query: 查询文本
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表
        """
        start_time = time.time()
        
        if not self.level_retrievers:
            return []
        
        # 从各层级检索
        all_level_results = []
        for i, retriever in enumerate(self.level_retrievers):
            results = retriever.retrieve(query, top_k, **kwargs)
            all_level_results.append({
                'level': i,
                'weight': self.level_weights[i],
                'results': results
            })
        
        # 融合各层级结果
        fused_results = self._fuse_hierarchical_results(all_level_results)
        
        end_time = time.time()
        self.last_retrieve_time = end_time - start_time
        
        return fused_results[:top_k]
    
    def _fuse_hierarchical_results(self, all_level_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        融合各层级结果
        
        Args:
            all_level_results: 各层级结果
            
        Returns:
            融合后的结果
        """
        doc_scores = {}
        
        for level_data in all_level_results:
            level = level_data['level']
            weight = level_data['weight']
            results = level_data['results']
            
            for doc in results:
                doc_id = doc['id']
                if doc_id not in doc_scores:
                    doc_scores[doc_id] = {
                        'score': 0.0,
                        'levels': [],
                        'text': doc['text'],
                        'metadata': doc['metadata']
                    }
                
                # 加权分数
                doc_scores[doc_id]['score'] += weight * doc['score']
                doc_scores[doc_id]['levels'].append(level)
        
        # 构建最终结果
        fused_results = []
        for doc_id, data in doc_scores.items():
            fused_results.append({
                'id': doc_id,
                'text': data['text'],
                'score': data['score'],
                'levels': data['levels'],
                'metadata': data['metadata']
            })
        
        return sorted(fused_results, key=lambda x: x['score'], reverse=True)
    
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
