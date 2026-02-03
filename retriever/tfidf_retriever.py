"""
TF-IDF检索器
"""

import time
from typing import List, Dict, Any
import numpy as np
from .retrievers import BaseRetriever

class TFIDFRetriever(BaseRetriever):
    """
    TF-IDF检索器，使用TF-IDF算法进行关键词检索
    """
    def __init__(self, documents: List[Dict[str, Any]] = None):
        """
        初始化TF-IDF检索器
        
        Args:
            documents: 文档列表
        """
        self.documents = documents or []
        self.vectorizer = None
        self.tfidf_matrix = None
        self._initialize_tfidf()
    
    def _initialize_tfidf(self):
        """
        初始化TF-IDF模型
        """
        if not self.documents:
            return
        
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer()
            texts = [doc['text'] for doc in self.documents]
            self.tfidf_matrix = self.vectorizer.fit_transform(texts)
        except ImportError:
            raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        添加文档
        
        Args:
            documents: 文档列表
        """
        self.documents.extend(documents)
        self._initialize_tfidf()
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用TF-IDF检索文档
        
        Args:
            query: 查询文本
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表
        """
        start_time = time.time()
        
        if not self.vectorizer or self.tfidf_matrix is None:
            return []
        
        # 转换查询为TF-IDF向量
        query_vector = self.vectorizer.transform([query])
        
        # 计算余弦相似度
        similarities = np.dot(self.tfidf_matrix.toarray(), query_vector.toarray().T).flatten()
        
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
