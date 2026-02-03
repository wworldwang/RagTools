#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Embedding Re-ranker检索器实现
使用嵌入模型进行重排序的检索技术
"""

from typing import List, Dict, Any
import numpy as np
from .retrievers import BaseRetriever
from embedding import BaseEmbedder
from vector import BaseVectorStore

class EmbeddingRerankerRetriever(BaseRetriever):
    def __init__(self, retriever: BaseRetriever, reranker_embedder: BaseEmbedder, top_k: int = 5, rerank_top_k: int = 20):
        """
        初始化Embedding Re-ranker检索器
        
        Args:
            retriever: 基础检索器
            reranker_embedder: 用于重排序的嵌入模型
            top_k: 最终返回的文档数量
            rerank_top_k: 重排序的候选文档数量
        """
        super().__init__()
        self.retriever = retriever
        self.reranker_embedder = reranker_embedder
        self.top_k = top_k
        self.rerank_top_k = rerank_top_k
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用Embedding Re-ranker检索文档
        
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
        
        # 2. 使用Embedding Re-ranker重排序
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
        使用Embedding Re-ranker重排序候选文档
        
        Args:
            query: 查询文本
            candidates: 候选文档列表
            
        Returns:
            重排序后的文档列表
        """
        # 获取查询嵌入
        query_embedding = self.reranker_embedder.embed(query)
        query_embedding = np.array(query_embedding)
        
        # 获取文档嵌入
        doc_embeddings = []
        for candidate in candidates:
            doc_text = candidate['text']
            embedding = self.reranker_embedder.embed(doc_text)
            doc_embeddings.append(embedding)
        
        doc_embeddings = np.array(doc_embeddings)
        
        # 计算查询与文档的相似度
        similarities = []
        for doc_emb in doc_embeddings:
            similarity = self._compute_similarity(query_embedding, doc_emb)
            similarities.append(similarity)
        
        # 更新文档分数
        for i, similarity in enumerate(similarities):
            candidates[i]['score'] = float(similarity)
        
        # 按分数排序
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        return candidates
    
    def _compute_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        计算两个向量的余弦相似度
        
        Args:
            vec1: 第一个向量
            vec2: 第二个向量
            
        Returns:
            余弦相似度分数
        """
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))
    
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
