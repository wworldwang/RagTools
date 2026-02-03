"""
多样性重排序策略
"""

import time
import numpy as np
from typing import List, Dict, Any
from .rerankers import BaseReranker

class DiversityReranker(BaseReranker):
    """
    多样性重排序策略，在保持相关性的同时增加结果的多样性
    """
    def __init__(self, base_reranker: BaseReranker = None, lambda_param: float = 0.5):
        """
        初始化多样性重排序器
        
        Args:
            base_reranker: 基础重排序器（用于计算初始相关性分数）
            lambda_param: 多样性参数（0-1），值越大越重视多样性
        """
        self.base_reranker = base_reranker
        self.lambda_param = lambda_param
        
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            self.vectorizer = TfidfVectorizer()
            self.cosine_similarity = cosine_similarity
        except ImportError:
            raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用多样性策略重排序文档
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        # 如果有基础重排序器，先计算初始分数
        if self.base_reranker:
            documents = self.base_reranker.rerank(query, documents, len(documents))
        else:
            # 否则使用原始顺序
            for i, doc in enumerate(documents):
                doc['rerank_score'] = 1.0 - (i / len(documents))
        
        # 计算文档的TF-IDF向量
        texts = [doc['text'] for doc in documents]
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        
        # 使用MMR算法进行多样性重排序
        selected_docs = self._mmr_rerank(documents, tfidf_matrix, top_k)
        
        end_time = time.time()
        self.last_rerank_time = end_time - start_time
        
        return selected_docs
    
    def _mmr_rerank(self, documents: List[Dict[str, Any]], tfidf_matrix, k: int) -> List[Dict[str, Any]]:
        """
        使用Maximal Marginal Relevance (MMR)算法进行重排序
        
        Args:
            documents: 文档列表
            tfidf_matrix: TF-IDF矩阵
            k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        selected_indices = []
        remaining_indices = list(range(len(documents)))
        
        # 选择第一个文档（相关性最高的）
        first_idx = max(remaining_indices, key=lambda i: documents[i]['rerank_score'])
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)
        
        # 迭代选择剩余文档
        while len(selected_indices) < k and remaining_indices:
            best_idx = None
            best_score = -float('inf')
            
            for idx in remaining_indices:
                # 计算相关性分数
                relevance = documents[idx]['rerank_score']
                
                # 计算与已选文档的最大相似度
                max_similarity = 0.0
                for selected_idx in selected_indices:
                    similarity = self.cosine_similarity(
                        tfidf_matrix[idx:idx+1], 
                        tfidf_matrix[selected_idx:selected_idx+1]
                    )[0][0]
                    max_similarity = max(max_similarity, similarity)
                
                # 计算MMR分数
                mmr_score = self.lambda_param * relevance - (1 - self.lambda_param) * max_similarity
                
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_idx = idx
            
            if best_idx is not None:
                selected_indices.append(best_idx)
                remaining_indices.remove(best_idx)
        
        # 返回选中的文档
        return [documents[i] for i in selected_indices]
    
    def _compute_diversity_score(self, documents: List[Dict[str, Any]], tfidf_matrix) -> float:
        """
        计算文档集合的多样性分数
        
        Args:
            documents: 文档列表
            tfidf_matrix: TF-IDF矩阵
            
        Returns:
            多样性分数
        """
        if len(documents) < 2:
            return 0.0
        
        # 计算所有文档对之间的平均相似度
        similarities = []
        for i in range(len(documents)):
            for j in range(i + 1, len(documents)):
                sim = self.cosine_similarity(
                    tfidf_matrix[i:i+1], 
                    tfidf_matrix[j:j+1]
                )[0][0]
                similarities.append(sim)
        
        # 多样性 = 1 - 平均相似度
        return 1.0 - np.mean(similarities)
