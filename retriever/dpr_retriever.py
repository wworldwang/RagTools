#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DPR检索器实现 (Dense Passage Retrieval)
使用密集向量表示的段落检索技术
"""

from typing import List, Dict, Any
from .retrievers import BaseRetriever
from embedding import BaseEmbedder
from vector import BaseVectorStore

class DPRRetriever(BaseRetriever):
    def __init__(self, query_embedder: BaseEmbedder, passage_embedder: BaseEmbedder, vector_store: BaseVectorStore):
        """
        初始化DPR检索器
        
        Args:
            query_embedder: 查询编码器
            passage_embedder: 段落编码器
            vector_store: 向量存储
        """
        super().__init__()
        self.query_embedder = query_embedder
        self.passage_embedder = passage_embedder
        self.vector_store = vector_store
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用DPR算法检索文档
        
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
        
        # 1. 使用查询编码器编码查询
        query_embedding = self.query_embedder.embed(query)
        
        # 2. 在向量存储中检索相关段落
        results = self.vector_store.search(query_embedding, top_k)
        
        # 缓存结果
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        return results
    
    def add_passages(self, passages: List[str], metadatas: List[Dict[str, Any]] = None) -> List[str]:
        """
        添加段落到向量存储
        
        Args:
            passages: 段落列表
            metadatas: 元数据列表
            
        Returns:
            文档ID列表
        """
        if metadatas is None:
            metadatas = [{} for _ in passages]
        
        # 使用段落编码器编码所有段落
        embeddings = []
        for passage in passages:
            embedding = self.passage_embedder.embed(passage)
            embeddings.append(embedding)
        
        # 添加到向量存储
        ids = self.vector_store.add(passages, embeddings, metadatas)
        return ids
    
    def batch_retrieve(self, queries: List[str], top_k: int = 5) -> List[List[Dict[str, Any]]]:
        """
        批量检索
        
        Args:
            queries: 查询列表
            top_k: 返回文档数量
            
        Returns:
            检索结果列表
        """
        results = []
        for query in queries:
            result = self.retrieve(query, top_k)
            results.append(result)
        return results
