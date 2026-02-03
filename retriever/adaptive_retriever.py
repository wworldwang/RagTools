#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Adaptive Retrieval检索器实现
根据查询特点自动选择检索策略的技术
"""

from typing import List, Dict, Any
from .retrievers import BaseRetriever
from embedding import BaseEmbedder
from vector import BaseVectorStore

class AdaptiveRetriever(BaseRetriever):
    def __init__(self, embedder: BaseEmbedder, vector_store: BaseVectorStore, retrievers: Dict[str, BaseRetriever] = None):
        """
        初始化Adaptive Retrieval检索器
        
        Args:
            embedder: 嵌入模型
            vector_store: 向量存储
            retrievers: 可用检索器字典
        """
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        
        # 初始化默认检索器
        self.retrievers = retrievers or {}
        
        # 如果没有提供检索器，创建默认检索器
        if not self.retrievers:
            from .retrievers import VectorRetriever, HybridRetriever
            from .bm25_retriever import BM25Retriever
            
            self.retrievers['vector'] = VectorRetriever(embedder, vector_store)
            self.retrievers['hybrid'] = HybridRetriever(embedder, vector_store)
            
            # 创建BM25检索器
            bm25_retriever = BM25Retriever()
            self.retrievers['keyword'] = bm25_retriever
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        根据查询特点自适应选择检索策略
        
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
        
        # 分析查询类型
        query_type = self._analyze_query(query)
        
        # 选择合适的检索器
        retriever = self._select_retriever(query_type)
        
        # 执行检索
        results = retriever.retrieve(query, top_k, **kwargs)
        
        # 缓存结果
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        return results
    
    def _analyze_query(self, query: str) -> str:
        """
        分析查询类型
        
        Args:
            query: 查询文本
            
        Returns:
            查询类型: 'keyword', 'semantic', 'hybrid'
        """
        # 简单的查询类型分析
        query_length = len(query)
        query_words = len(query.split())
        
        # 关键词型查询：短且包含具体术语
        if query_length < 30 and query_words < 5:
            return 'keyword'
        # 语义型查询：长且包含完整句子
        elif query_length > 50 and query_words > 8:
            return 'semantic'
        # 混合型查询：介于两者之间
        else:
            return 'hybrid'
    
    def _select_retriever(self, query_type: str) -> BaseRetriever:
        """
        根据查询类型选择检索器
        
        Args:
            query_type: 查询类型
            
        Returns:
            检索器实例
        """
        if query_type == 'keyword' and 'keyword' in self.retrievers:
            return self.retrievers['keyword']
        elif query_type == 'semantic' and 'vector' in self.retrievers:
            return self.retrievers['vector']
        elif 'hybrid' in self.retrievers:
            return self.retrievers['hybrid']
        else:
            # 默认使用向量检索器
            if 'vector' in self.retrievers:
                return self.retrievers['vector']
            else:
                # 如果没有向量检索器，返回第一个可用的检索器
                return next(iter(self.retrievers.values()))
    
    def add_retriever(self, name: str, retriever: BaseRetriever):
        """
        添加自定义检索器
        
        Args:
            name: 检索器名称
            retriever: 检索器实例
        """
        self.retrievers[name] = retriever
    
    def remove_retriever(self, name: str):
        """
        移除检索器
        
        Args:
            name: 检索器名称
        """
        if name in self.retrievers:
            del self.retrievers[name]
