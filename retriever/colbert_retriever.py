#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ColBERT检索器实现 (Contextualized BERT)
使用late interaction机制的精确检索技术
"""

from typing import List, Dict, Any
import numpy as np
from .retrievers import BaseRetriever
from embedding import BaseEmbedder
from vector import BaseVectorStore

class ColBERTRetriever(BaseRetriever):
    def __init__(self, embedder: BaseEmbedder, vector_store: BaseVectorStore, max_doc_length: int = 128):
        """
        初始化ColBERT检索器
        
        Args:
            embedder: 嵌入模型
            vector_store: 向量存储
            max_doc_length: 文档最大长度
        """
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.max_doc_length = max_doc_length
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用ColBERT风格的late interaction检索文档
        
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
        
        # 1. 获取候选文档
        query_embedding = self.embedder.embed(query)
        candidate_docs = self.vector_store.search(query_embedding, top_k * 2)
        
        if not candidate_docs:
            return []
        
        # 2. 对每个候选文档使用late interaction计算分数
        scored_docs = []
        
        for doc in candidate_docs:
            # 计算late interaction分数
            colbert_score = self._compute_late_interaction_score(query, doc['text'])
            
            # 更新文档分数
            doc_with_score = doc.copy()
            doc_with_score['score'] = colbert_score
            scored_docs.append(doc_with_score)
        
        # 3. 按ColBERT分数排序并返回top_k
        scored_docs.sort(key=lambda x: x['score'], reverse=True)
        results = scored_docs[:top_k]
        
        # 缓存结果
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        return results
    
    def _compute_late_interaction_score(self, query: str, document: str) -> float:
        """
        计算查询和文档之间的late interaction分数
        
        Args:
            query: 查询文本
            document: 文档文本
            
        Returns:
            ColBERT风格的相似度分数
        """
        # 1. 将查询和文档分割成token
        query_tokens = self._tokenize(query)
        doc_tokens = self._tokenize(document)
        
        # 2. 为每个token生成嵌入
        query_embeddings = []
        for token in query_tokens:
            if token.strip():
                embedding = self.embedder.embed(token)
                query_embeddings.append(embedding)
        
        doc_embeddings = []
        for token in doc_tokens[:self.max_doc_length]:  # 限制文档长度
            if token.strip():
                embedding = self.embedder.embed(token)
                doc_embeddings.append(embedding)
        
        if not query_embeddings or not doc_embeddings:
            return 0.0
        
        # 3. 计算token级别的相似度矩阵
        query_embeddings = np.array(query_embeddings)
        doc_embeddings = np.array(doc_embeddings)
        
        # 计算每个查询token与所有文档token的相似度
        similarities = []
        for q_emb in query_embeddings:
            # 计算与所有文档token的相似度
            doc_sims = self._compute_token_similarity(q_emb, doc_embeddings)
            # 取最大值（找到最匹配的文档token）
            max_sim = np.max(doc_sims)
            similarities.append(max_sim)
        
        # 4. 平均所有查询token的最大相似度
        avg_score = np.mean(similarities)
        return float(avg_score)
    
    def _tokenize(self, text: str) -> List[str]:
        """
        简单的tokenization
        
        Args:
            text: 输入文本
            
        Returns:
            token列表
        """
        # 这里使用简单的分词，实际应用中可以使用更复杂的分词器
        return text.split()
    
    def _compute_token_similarity(self, q_emb: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        """
        计算查询token与文档token的相似度
        
        Args:
            q_emb: 查询token嵌入
            doc_embeddings: 文档token嵌入矩阵
            
        Returns:
            相似度数组
        """
        # 计算余弦相似度
        dot_products = np.dot(doc_embeddings, q_emb)
        q_norm = np.linalg.norm(q_emb)
        doc_norms = np.linalg.norm(doc_embeddings, axis=1)
        
        # 避免除零
        with np.errstate(divide='ignore', invalid='ignore'):
            similarities = dot_products / (q_norm * doc_norms)
            similarities[np.isnan(similarities)] = 0.0
        
        return similarities
