#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Semantic Chunk检索器实现
基于语义块的检索技术
"""

from typing import List, Dict, Any
import numpy as np
from .retrievers import BaseRetriever
from embedding import BaseEmbedder
from vector import BaseVectorStore

class SemanticChunkRetriever(BaseRetriever):
    def __init__(self, embedder: BaseEmbedder, vector_store: BaseVectorStore, chunk_size: int = 200, chunk_overlap: int = 50):
        """
        初始化Semantic Chunk检索器
        
        Args:
            embedder: 嵌入模型
            vector_store: 向量存储
            chunk_size: 块大小（字符数）
            chunk_overlap: 块重叠大小（字符数）
        """
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        检索语义相关的文档块
        
        Args:
            query: 查询文本
            top_k: 返回文档块数量
            **kwargs: 额外参数
            
        Returns:
            检索结果列表
        """
        # 检查缓存
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        # 获取查询嵌入
        query_embedding = self.embedder.embed(query)
        
        # 检索相关块
        results = self.vector_store.search(query_embedding, top_k)
        
        # 缓存结果
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        return results
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        添加文档并自动分块
        
        Args:
            documents: 文档列表，每个文档包含'text'字段
        """
        all_chunks = []
        all_embeddings = []
        all_metadatas = []
        
        for doc in documents:
            text = doc.get('text', '')
            metadata = {k: v for k, v in doc.items() if k != 'text'}
            
            # 分块
            chunks = self._chunk_text(text)
            
            for i, chunk in enumerate(chunks):
                # 为每个块生成嵌入
                embedding = self.embedder.embed(chunk)
                
                # 构建块的元数据
                chunk_metadata = metadata.copy()
                chunk_metadata['chunk_id'] = i
                chunk_metadata['chunk_count'] = len(chunks)
                
                all_chunks.append(chunk)
                all_embeddings.append(embedding)
                all_metadatas.append(chunk_metadata)
        
        # 添加到向量存储
        if all_chunks:
            self.vector_store.add(all_chunks, all_embeddings, all_metadatas)
    
    def _chunk_text(self, text: str) -> List[str]:
        """
        将文本分块
        
        Args:
            text: 输入文本
            
        Returns:
            文本块列表
        """
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            end = min(start + self.chunk_size, text_length)
            
            # 尝试在句子边界分割
            if end < text_length:
                # 寻找最近的句子结束符
                for i in range(end, max(start, end - 100), -1):
                    if text[i] in ['.', '!', '?', '。', '！', '？']:
                        end = i + 1
                        break
            
            chunk = text[start:end].strip()
            if chunk:
                chunks.append(chunk)
            
            # 移动到下一个块，考虑重叠
            start = end - self.chunk_overlap
            if start < 0:
                start = 0
        
        return chunks
