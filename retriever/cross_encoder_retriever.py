#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Cross-Encoder检索器实现
使用深度神经网络直接计算查询-文档对相关性的检索技术
"""

from typing import List, Dict, Any
from .retrievers import BaseRetriever
from embedding import BaseEmbedder
from vector import BaseVectorStore

class CrossEncoderRetriever(BaseRetriever):
    def __init__(self, retriever: BaseRetriever, cross_encoder: Any, top_k: int = 5, rerank_top_k: int = 20):
        """
        初始化Cross-Encoder检索器
        
        Args:
            retriever: 基础检索器（如VectorRetriever）
            cross_encoder: Cross-Encoder模型，需要实现predict方法
            top_k: 最终返回的文档数量
            rerank_top_k: 重排序的候选文档数量
        """
        super().__init__()
        self.retriever = retriever
        self.cross_encoder = cross_encoder
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用Cross-Encoder重排序检索文档
        
        Args:
            query: 查询文本
            top_k: 返回文档数量
            **kwargs: 额外参数
            
        Returns:
            检索结果列表
        """
        # 检查缓存
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        # 1. 使用基础检索器获取候选文档
        candidates = self.retriever.retrieve(query, top_k=self.rerank_top_k, **kwargs)
        
        if not candidates:
            return []
        
        # 2. 使用Cross-Encoder重排序
        reranked_candidates = self._rerank(query, candidates)
        
        # 3. 返回top_k结果
        results = reranked_candidates[:top_k]
        
        # 缓存结果
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        return results
    
    def _rerank(self, query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        使用Cross-Encoder重排序候选文档
        
        Args:
            query: 查询文本
            candidates: 候选文档列表
            
        Returns:
            重排序后的文档列表
        """
        # 准备查询-文档对
        pairs = []
        for candidate in candidates:
            doc_text = candidate['text']
            pairs.append([query, doc_text])
        
        # 使用Cross-Encoder预测相关性分数
        try:
            # 假设cross_encoder实现了predict方法
            scores = self.cross_encoder.predict(pairs)
        except Exception as e:
            # 如果没有predict方法，尝试使用其他方法
            # 这里提供一个简单的回退方案
            scores = [candidate.get('score', 0.0) for candidate in candidates]
        
        # 更新文档分数
        for i, score in enumerate(scores):
            candidates[i]['score'] = float(score)
        
        # 按分数排序
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        return candidates
    
    def enable_cache(self):
        """
        启用缓存
        """
        super().enable_cache()
        if hasattr(self.retriever, 'enable_cache'):
            self.retriever.enable_cache()
    
    def disable_cache(self):
        """
        禁用缓存
        """
        super().disable_cache()
        if hasattr(self.retriever, 'disable_cache'):
            self.retriever.disable_cache()
    
    def clear_cache(self):
        """
        清除缓存
        """
        super().clear_cache()
        if hasattr(self.retriever, 'clear_cache'):
            self.retriever.clear_cache()
