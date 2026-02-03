"""
MMR重排序策略
"""

import time
import numpy as np
from typing import List, Dict, Any
from .rerankers import BaseReranker

class MMRReranker(BaseReranker):
    """
    Maximal Marginal Relevance (MMR) 重排序策略
    在相关性和多样性之间找到平衡
    """
    def __init__(self, base_reranker: BaseReranker = None, lambda_param: float = 0.5, 
                 similarity_threshold: float = 0.7):
        """
        初始化MMR重排序器
        
        Args:
            base_reranker: 基础重排序器（用于计算初始相关性分数）
            lambda_param: 平衡参数（0-1），值越大越重视相关性
            similarity_threshold: 相似度阈值，超过此值的文档被认为过于相似
        """
        self.base_reranker = base_reranker
        self.lambda_param = lambda_param
        self.similarity_threshold = similarity_threshold
        
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            from sklearn.metrics.pairwise import cosine_similarity
            self.vectorizer = TfidfVectorizer()
            self.cosine_similarity = cosine_similarity
        except ImportError:
            raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用MMR算法重排序文档
        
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
        
        # 使用MMR算法进行重排序
        selected_docs = self._mmr_algorithm(documents, tfidf_matrix, top_k)
        
        end_time = time.time()
        self.last_rerank_time = end_time - start_time
        
        return selected_docs
    
    def _mmr_algorithm(self, documents: List[Dict[str, Any]], tfidf_matrix, k: int) -> List[Dict[str, Any]]:
        """
        实现MMR算法
        
        Args:
            documents: 文档列表
            tfidf_matrix: TF-IDF矩阵
            k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        selected_indices = []
        remaining_indices = list(range(len(documents)))
        
        # 第一步：选择相关性最高的文档
        first_idx = max(remaining_indices, key=lambda i: documents[i]['rerank_score'])
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)
        
        # 第二步：迭代选择剩余文档
        while len(selected_indices) < k and remaining_indices:
            best_idx = None
            best_mmr_score = -float('inf')
            
            for idx in remaining_indices:
                # 计算相关性分数
                relevance_score = documents[idx]['rerank_score']
                
                # 计算与已选文档的最大相似度
                max_similarity = 0.0
                for selected_idx in selected_indices:
                    similarity = self.cosine_similarity(
                        tfidf_matrix[idx:idx+1], 
                        tfidf_matrix[selected_idx:selected_idx+1]
                    )[0][0]
                    max_similarity = max(max_similarity, similarity)
                
                # 计算MMR分数
                mmr_score = (self.lambda_param * relevance_score) - ((1 - self.lambda_param) * max_similarity)
                
                # 更新最佳候选
                if mmr_score > best_mmr_score:
                    best_mmr_score = mmr_score
                    best_idx = idx
            
            if best_idx is not None:
                selected_indices.append(best_idx)
                remaining_indices.remove(best_idx)
        
        # 返回选中的文档
        reranked_docs = [documents[i] for i in selected_indices]
        
        # 更新MMR分数
        for i, doc in enumerate(reranked_docs):
            doc['mmr_score'] = 1.0 - (i / len(reranked_docs))
        
        return reranked_docs
    
    def _compute_query_relevance(self, query: str, documents: List[Dict[str, Any]], tfidf_matrix) -> np.ndarray:
        """
        计算查询与文档的相关性
        
        Args:
            query: 查询文本
            documents: 文档列表
            tfidf_matrix: TF-IDF矩阵
            
        Returns:
            相关性分数数组
        """
        # 将查询转换为TF-IDF向量
        query_vector = self.vectorizer.transform([query])
        
        # 计算查询与所有文档的余弦相似度
        similarities = self.cosine_similarity(query_vector, tfidf_matrix).flatten()
        
        return similarities
    
    def _filter_similar_docs(self, documents: List[Dict[str, Any]], tfidf_matrix, 
                           threshold: float) -> List[int]:
        """
        过滤掉过于相似的文档
        
        Args:
            documents: 文档列表
            tfidf_matrix: TF-IDF矩阵
            threshold: 相似度阈值
            
        Returns:
            保留的文档索引列表
        """
        kept_indices = []
        
        for i in range(len(documents)):
            is_similar = False
            
            for j in kept_indices:
                similarity = self.cosine_similarity(
                    tfidf_matrix[i:i+1], 
                    tfidf_matrix[j:j+1]
                )[0][0]
                
                if similarity > threshold:
                    is_similar = True
                    break
            
            if not is_similar:
                kept_indices.append(i)
        
        return kept_indices
