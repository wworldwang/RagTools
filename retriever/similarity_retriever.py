"""
相似度检索器
"""

import time
from typing import List, Dict, Any
import numpy as np
from .retrievers import BaseRetriever

class SimilarityRetriever(BaseRetriever):
    """
    相似度检索器，基于相似度计算进行检索
    """
    def __init__(self, documents: List[Dict[str, Any]] = None, 
                 similarity_method: str = 'cosine'):
        """
        初始化相似度检索器
        
        Args:
            documents: 文档列表
            similarity_method: 相似度计算方法（cosine: 余弦, euclidean: 欧几里得, jaccard: Jaccard）
        """
        self.documents = documents or []
        self.similarity_method = similarity_method
        self.document_vectors = None
        self._initialize_vectors()
    
    def _initialize_vectors(self):
        """
        初始化文档向量
        """
        if not self.documents:
            return
        
        # 简单的词袋模型向量
        self.document_vectors = []
        self.vocabulary = set()
        
        # 构建词汇表
        for doc in self.documents:
            words = doc['text'].lower().split()
            self.vocabulary.update(words)
        
        self.vocabulary = sorted(list(self.vocabulary))
        
        # 构建文档向量
        for doc in self.documents:
            words = doc['text'].lower().split()
            vector = self._build_vector(words)
            self.document_vectors.append(vector)
    
    def _build_vector(self, words: List[str]) -> np.ndarray:
        """
        构建词袋向量
        
        Args:
            words: 词列表
            
        Returns:
            向量
        """
        vector = np.zeros(len(self.vocabulary))
        word_counts = {}
        
        for word in words:
            word_counts[word] = word_counts.get(word, 0) + 1
        
        for i, vocab_word in enumerate(self.vocabulary):
            if vocab_word in word_counts:
                vector[i] = word_counts[vocab_word]
        
        return vector
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        添加文档
        
        Args:
            documents: 文档列表
        """
        self.documents.extend(documents)
        self._initialize_vectors()
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用相似度检索文档
        
        Args:
            query: 查询文本
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表
        """
        start_time = time.time()
        
        if not self.documents or self.document_vectors is None:
            return []
        
        # 构建查询向量
        query_words = query.lower().split()
        query_vector = self._build_vector(query_words)
        
        # 计算相似度
        similarities = []
        for i, doc_vector in enumerate(self.document_vectors):
            if self.similarity_method == 'cosine':
                similarity = self._cosine_similarity(query_vector, doc_vector)
            elif self.similarity_method == 'euclidean':
                similarity = self._euclidean_similarity(query_vector, doc_vector)
            elif self.similarity_method == 'jaccard':
                similarity = self._jaccard_similarity(query_words, self.documents[i]['text'].lower().split())
            else:
                similarity = self._cosine_similarity(query_vector, doc_vector)
            
            similarities.append(similarity)
        
        # 获取top_k结果
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        # 构建结果
        results = []
        for idx in top_indices:
            if idx < len(self.documents):
                doc = self.documents[idx].copy()
                doc['score'] = float(similarities[idx])
                results.append(doc)
        
        end_time = time.time()
        self.last_retrieve_time = end_time - start_time
        
        return results
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        计算余弦相似度
        
        Args:
            vec1: 向量1
            vec2: 向量2
            
        Returns:
            相似度
        """
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return np.dot(vec1, vec2) / (norm1 * norm2)
    
    def _euclidean_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        计算欧几里得相似度
        
        Args:
            vec1: 向量1
            vec2: 向量2
            
        Returns:
            相似度
        """
        distance = np.linalg.norm(vec1 - vec2)
        max_distance = np.sqrt(len(vec1))
        
        if max_distance == 0:
            return 0.0
        
        return 1.0 - (distance / max_distance)
    
    def _jaccard_similarity(self, words1: List[str], words2: List[str]) -> float:
        """
        计算Jaccard相似度
        
        Args:
            words1: 词列表1
            words2: 词列表2
            
        Returns:
            相似度
        """
        set1 = set(words1)
        set2 = set(words2)
        
        intersection = len(set1 & set2)
        union = len(set1 | set2)
        
        if union == 0:
            return 0.0
        
        return intersection / union
    
    def batch_retrieve(self, queries: List[str], top_k: int = 5) -> List[List[Dict[str, Any]]]:
        """
        批量检索
        
        Args:
            queries: 查询列表
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表的列表
        """
        results = []
        for query in queries:
            result = self.retrieve(query, top_k)
            results.append(result)
        return results
