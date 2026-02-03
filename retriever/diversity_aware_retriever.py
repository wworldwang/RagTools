#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diversity-Aware检索器实现
注重检索结果多样性的技术
"""

from typing import List, Dict, Any
import numpy as np
from .retrievers import BaseRetriever
from embedding import BaseEmbedder
from vector import BaseVectorStore

class DiversityAwareRetriever(BaseRetriever):
    def __init__(self, embedder: BaseEmbedder, vector_store: BaseVectorStore, diversity_weight: float = 0.5, cluster_count: int = 3):
        """
        初始化Diversity-Aware检索器
        
        Args:
            embedder: 嵌入模型
            vector_store: 向量存储
            diversity_weight: 多样性权重，范围[0, 1]
            cluster_count: 聚类数量
        """
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.diversity_weight = diversity_weight
        self.cluster_count = cluster_count
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        检索具有多样性的相关文档
        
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
        
        # 1. 获取相关文档池
        query_embedding = self.embedder.embed(query)
        candidate_docs = self.vector_store.search(query_embedding, top_k * 3)
        
        if not candidate_docs:
            return []
        
        # 2. 聚类文档以提高多样性
        clustered_docs = self._cluster_docs(candidate_docs, query_embedding)
        
        # 3. 从每个聚类中选择文档
        diverse_docs = self._select_from_clusters(clustered_docs, top_k)
        
        # 缓存结果
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = diverse_docs
        
        return diverse_docs
    
    def _cluster_docs(self, docs: List[Dict[str, Any]], query_embedding: List[float]) -> Dict[int, List[Dict[str, Any]]]:
        """
        聚类文档
        
        Args:
            docs: 文档列表
            query_embedding: 查询嵌入
            
        Returns:
            聚类结果，键为聚类ID，值为文档列表
        """
        if len(docs) <= self.cluster_count:
            # 如果文档数量少于聚类数量，每个文档为一个聚类
            clusters = {i: [doc] for i, doc in enumerate(docs)}
            return clusters
        
        # 提取文档嵌入
        doc_embeddings = []
        for doc in docs:
            doc_text = doc['text']
            embedding = self.embedder.embed(doc_text)
            doc_embeddings.append(embedding)
        
        doc_embeddings = np.array(doc_embeddings)
        
        # 使用简单的K-means聚类
        clusters = self._simple_kmeans(doc_embeddings, docs, self.cluster_count)
        
        return clusters
    
    def _simple_kmeans(self, embeddings: np.ndarray, docs: List[Dict[str, Any]], k: int) -> Dict[int, List[Dict[str, Any]]]:
        """
        简单的K-means聚类
        
        Args:
            embeddings: 嵌入矩阵
            docs: 文档列表
            k: 聚类数量
            
        Returns:
            聚类结果
        """
        # 初始化聚类中心
        centers = embeddings[:k]
        
        # 迭代聚类
        for _ in range(10):  # 最多迭代10次
            # 分配文档到最近的聚类中心
            assignments = []
            for emb in embeddings:
                distances = np.linalg.norm(emb - centers, axis=1)
                assignments.append(np.argmin(distances))
            
            # 更新聚类中心
            new_centers = []
            for i in range(k):
                cluster_embeddings = embeddings[np.array(assignments) == i]
                if len(cluster_embeddings) > 0:
                    new_centers.append(np.mean(cluster_embeddings, axis=0))
                else:
                    new_centers.append(centers[i])
            
            # 检查收敛
            if np.allclose(centers, new_centers):
                break
            centers = new_centers
        
        # 构建聚类结果
        clusters = {i: [] for i in range(k)}
        for i, doc in enumerate(docs):
            clusters[assignments[i]].append(doc)
        
        return clusters
    
    def _select_from_clusters(self, clusters: Dict[int, List[Dict[str, Any]]], top_k: int) -> List[Dict[str, Any]]:
        """
        从每个聚类中选择文档
        
        Args:
            clusters: 聚类结果
            top_k: 返回文档数量
            
        Returns:
            选择的文档列表
        """
        selected_docs = []
        
        # 计算每个聚类应选择的文档数量
        docs_per_cluster = top_k // len(clusters)
        remainder = top_k % len(clusters)
        
        # 从每个聚类中选择文档
        for i, cluster_docs in clusters.items():
            # 对聚类内文档按分数排序
            cluster_docs.sort(key=lambda x: x.get('score', 0), reverse=True)
            
            # 确定该聚类应选择的文档数量
            count = docs_per_cluster
            if i < remainder:
                count += 1
            
            # 选择文档
            selected_docs.extend(cluster_docs[:count])
            
            # 如果已经选够了，停止
            if len(selected_docs) >= top_k:
                break
        
        # 确保返回top_k文档
        return selected_docs[:top_k]
