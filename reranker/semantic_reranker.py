"""
语义重排序策略
"""

import time
import numpy as np
from typing import List, Dict, Any
from .rerankers import BaseReranker

class SemanticReranker(BaseReranker):
    """
    语义重排序策略，使用语义相似度进行重排序
    """
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2', device: str = None):
        """
        初始化语义重排序器
        
        Args:
            model_name: 嵌入模型名称
            device: 设备（cuda/cpu）
        """
        self.model_name = model_name
        self.device = device if device else ('cuda' if self._check_cuda() else 'cpu')
        
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name, device=self.device)
        except ImportError:
            raise ImportError("Please install sentence-transformers: pip install sentence-transformers")
    
    def _check_cuda(self) -> bool:
        """
        检查CUDA是否可用
        
        Returns:
            是否可用CUDA
        """
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用语义相似度重排序文档
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        # 编码查询
        query_embedding = self.model.encode([query], convert_to_numpy=True)
        
        # 编码文档
        doc_texts = [doc['text'] for doc in documents]
        doc_embeddings = self.model.encode(doc_texts, convert_to_numpy=True)
        
        # 计算余弦相似度
        similarities = self._cosine_similarity(query_embedding, doc_embeddings)
        
        # 为文档添加分数
        for doc, score in zip(documents, similarities):
            doc['rerank_score'] = float(score)
        
        # 排序并返回top_k
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        end_time = time.time()
        self.last_rerank_time = end_time - start_time
        
        return sorted_docs[:top_k]
    
    def _cosine_similarity(self, query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        """
        计算余弦相似度
        
        Args:
            query_embedding: 查询嵌入向量
            doc_embeddings: 文档嵌入向量矩阵
            
        Returns:
            相似度数组
        """
        # 归一化向量
        query_norm = query_embedding / np.linalg.norm(query_embedding, axis=1, keepdims=True)
        doc_norm = doc_embeddings / np.linalg.norm(doc_embeddings, axis=1, keepdims=True)
        
        # 计算点积
        similarities = np.dot(doc_norm, query_norm.T).flatten()
        
        return similarities
    
    def _euclidean_similarity(self, query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        """
        计算欧几里得距离的相似度
        
        Args:
            query_embedding: 查询嵌入向量
            doc_embeddings: 文档嵌入向量矩阵
            
        Returns:
            相似度数组
        """
        # 计算欧几里得距离
        distances = np.linalg.norm(doc_embeddings - query_embedding, axis=1)
        
        # 转换为相似度（距离越小，相似度越高）
        max_distance = np.max(distances)
        similarities = 1.0 - (distances / max_distance) if max_distance > 0 else np.ones_like(distances)
        
        return similarities
    
    def _dot_product_similarity(self, query_embedding: np.ndarray, doc_embeddings: np.ndarray) -> np.ndarray:
        """
        计算点积相似度
        
        Args:
            query_embedding: 查询嵌入向量
            doc_embeddings: 文档嵌入向量矩阵
            
        Returns:
            相似度数组
        """
        # 计算点积
        similarities = np.dot(doc_embeddings, query_embedding.T).flatten()
        
        return similarities
    
    def batch_rerank(self, queries: List[str], documents_list: List[List[Dict[str, Any]]], 
                    top_k: int = 5) -> List[List[Dict[str, Any]]]:
        """
        批量重排序
        
        Args:
            queries: 查询文本列表
            documents_list: 文档列表的列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表的列表
        """
        results = []
        
        for query, documents in zip(queries, documents_list):
            result = self.rerank(query, documents, top_k)
            results.append(result)
        
        return results
