#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MMR检索器实现 (Maximum Marginal Relevance)
平衡相关性和多样性的检索技术
"""

from typing import List, Dict, Any
import numpy as np
from .retrievers import BaseRetriever
from embedding import BaseEmbedder
from vector import BaseVectorStore

class MMRRetriever(BaseRetriever):
    def __init__(self, embedder: BaseEmbedder, vector_store: BaseVectorStore, lambda_param: float = 0.5):
        """
        初始化MMR检索器
        
        Args:
            embedder: 嵌入模型
            vector_store: 向量存储
            lambda_param: 相关性权重，范围[0, 1]
                         - 接近1: 更注重相关性
                         - 接近0: 更注重多样性
        """
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.lambda_param = lambda_param
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用MMR算法检索文档
        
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
        
        # 1. 首先获取相关文档池
        query_embedding = self.embedder.embed(query)
        candidate_docs = self.vector_store.search(query_embedding, top_k * 3)  # 获取更多候选
        
        if not candidate_docs:
            return []
        
        # 2. 提取文档文本和嵌入
        doc_texts = [doc['text'] for doc in candidate_docs]
        doc_embeddings = [self.embedder.embed(text) for text in doc_texts]
        doc_embeddings = np.array(doc_embeddings)
        query_embedding = np.array(query_embedding)
        
        # 3. 计算每个文档与查询的相关性分数
        relevance_scores = self._compute_similarity(query_embedding, doc_embeddings)
        
        # 4. 使用MMR算法选择文档
        selected_docs = []
        selected_indices = []
        
        # 首先选择相关性最高的文档
        first_idx = np.argmax(relevance_scores)
        selected_indices.append(first_idx)
        selected_docs.append(candidate_docs[first_idx])
        
        # 迭代选择剩余文档
        while len(selected_docs) < top_k and len(selected_indices) < len(candidate_docs):
            mmr_scores = []
            
            for i in range(len(candidate_docs)):
                if i not in selected_indices:
                    # 计算相关性分数
                    rel_score = relevance_scores[i]
                    
                    # 计算与已选文档的多样性分数（最小相似度）
                    if selected_indices:
                        diversity_scores = []
                        for j in selected_indices:
                            sim = self._compute_similarity(
                                doc_embeddings[i], 
                                doc_embeddings[j]
                            )
                            diversity_scores.append(sim)
                        diversity_score = min(diversity_scores)
                    else:
                        diversity_score = 0
                    
                    # 计算MMR分数
                    mmr_score = self.lambda_param * rel_score - \
                               (1 - self.lambda_param) * diversity_score
                    mmr_scores.append((i, mmr_score))
            
            if mmr_scores:
                # 选择MMR分数最高的文档
                best_idx, _ = max(mmr_scores, key=lambda x: x[1])
                selected_indices.append(best_idx)
                selected_docs.append(candidate_docs[best_idx])
            else:
                break
        
        # 缓存结果
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = selected_docs
        
        return selected_docs
    
    def _compute_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        计算两个向量的余弦相似度
        
        Args:
            vec1: 第一个向量
            vec2: 第二个向量
            
        Returns:
            余弦相似度分数
        """
        if vec1.ndim == 1 and vec2.ndim == 1:
            # 单个向量之间的相似度
            dot_product = np.dot(vec1, vec2)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2)
            
            if norm1 == 0 or norm2 == 0:
                return 0.0
            
            return dot_product / (norm1 * norm2)
        elif vec1.ndim == 1 and vec2.ndim == 2:
            # 单个向量与多个向量的相似度
            dot_products = np.dot(vec2, vec1)
            norm1 = np.linalg.norm(vec1)
            norm2 = np.linalg.norm(vec2, axis=1)
            
            # 避免除零
            with np.errstate(divide='ignore', invalid='ignore'):
                similarities = dot_products / (norm1 * norm2)
                similarities[np.isnan(similarities)] = 0.0
            
            return similarities
        else:
            return 0.0
    
    def set_lambda(self, lambda_param: float):
        """
        设置MMR的lambda参数
        
        Args:
            lambda_param: 相关性权重，范围[0, 1]
        """
        if 0 <= lambda_param <= 1:
            self.lambda_param = lambda_param
        else:
            raise ValueError("lambda_param must be between 0 and 1")
