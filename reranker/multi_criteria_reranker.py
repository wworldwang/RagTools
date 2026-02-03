"""
多标准重排序策略
"""

import time
from typing import List, Dict, Any, Callable
from .rerankers import BaseReranker

class MultiCriteriaReranker(BaseReranker):
    """
    多标准重排序策略，结合多个重排序标准进行综合排序
    """
    def __init__(self, criteria: List[Dict[str, Any]] = None, weights: List[float] = None):
        """
        初始化多标准重排序器
        
        Args:
            criteria: 标准列表，每个标准包含name和scorer
            weights: 权重列表，对应每个标准的重要性
        """
        self.criteria = criteria or []
        self.weights = weights or [1.0] * len(self.criteria)
        
        # 验证权重
        if len(self.weights) != len(self.criteria):
            raise ValueError("Number of weights must match number of criteria")
        
        # 归一化权重
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]
    
    def add_criterion(self, name: str, scorer: Callable, weight: float = 1.0):
        """
        添加重排序标准
        
        Args:
            name: 标准名称
            scorer: 评分函数，接受(query, documents)返回分数列表
            weight: 权重
        """
        self.criteria.append({'name': name, 'scorer': scorer})
        self.weights.append(weight)
        
        # 重新归一化权重
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用多标准重排序文档
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        if not self.criteria:
            return documents[:top_k]
        
        # 计算每个标准的分数
        all_scores = []
        for criterion in self.criteria:
            scorer = criterion['scorer']
            scores = scorer(query, documents)
            all_scores.append(scores)
        
        # 计算综合分数
        combined_scores = self._combine_scores(all_scores, self.weights)
        
        # 为文档添加分数
        for doc, score in zip(documents, combined_scores):
            doc['rerank_score'] = score
            doc['criteria_scores'] = {}
            for i, criterion in enumerate(self.criteria):
                doc['criteria_scores'][criterion['name']] = all_scores[i][documents.index(doc)]
        
        # 排序并返回top_k
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        end_time = time.time()
        self.last_rerank_time = end_time - start_time
        
        return sorted_docs[:top_k]
    
    def _combine_scores(self, all_scores: List[List[float]], weights: List[float]) -> List[float]:
        """
        组合多个标准的分数
        
        Args:
            all_scores: 所有标准的分数列表
            weights: 权重列表
            
        Returns:
            综合分数列表
        """
        combined = []
        
        for i in range(len(all_scores[0])):
            weighted_sum = 0.0
            for j, scores in enumerate(all_scores):
                weighted_sum += weights[j] * scores[i]
            combined.append(weighted_sum)
        
        return combined
    
    def _normalize_scores(self, scores: List[float]) -> List[float]:
        """
        归一化分数到[0, 1]范围
        
        Args:
            scores: 原始分数列表
            
        Returns:
            归一化后的分数列表
        """
        if not scores:
            return scores
        
        min_score = min(scores)
        max_score = max(scores)
        score_range = max_score - min_score
        
        if score_range == 0:
            return [0.5] * len(scores)
        
        return [(score - min_score) / score_range for score in scores]
    
    def set_weights(self, weights: List[float]):
        """
        设置权重
        
        Args:
            weights: 新的权重列表
        """
        if len(weights) != len(self.criteria):
            raise ValueError("Number of weights must match number of criteria")
        
        self.weights = weights
        
        # 归一化权重
        total_weight = sum(self.weights)
        if total_weight > 0:
            self.weights = [w / total_weight for w in self.weights]


def create_multi_criteria_reranker(criteria_config: List[Dict[str, Any]]) -> MultiCriteriaReranker:
    """
    创建多标准重排序器
    
    Args:
        criteria_config: 标准配置列表，每个配置包含name, type, weight等
        
    Returns:
        多标准重排序器实例
    """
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
