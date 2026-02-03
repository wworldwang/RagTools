"""
BM25检索器
"""

import time
from typing import List, Dict, Any
from .retrievers import BaseRetriever

class BM25Retriever(BaseRetriever):
    """
    BM25检索器，使用BM25算法进行关键词检索
    """
    def __init__(self, documents: List[Dict[str, Any]] = None, k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        """
        初始化BM25检索器
        
        Args:
            documents: 文档列表
            k1: BM25参数k1
            b: BM25参数b
            epsilon: BM25参数epsilon
        """
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        self.documents = documents or []
        self.bm25 = None
        self._initialize_bm25()
    
    def _initialize_bm25(self):
        """
        初始化BM25模型
        """
        if not self.documents:
            return
        
        try:
            from rank_bm25 import BM25Okapi
            tokenized_docs = [doc['text'].split() for doc in self.documents]
            self.bm25 = BM25Okapi(tokenized_docs, k1=self.k1, b=self.b, epsilon=self.epsilon)
        except ImportError:
            raise ImportError("Please install rank-bm25: pip install rank-bm25")
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        添加文档
        
        Args:
            documents: 文档列表
        """
        self.documents.extend(documents)
        self._initialize_bm25()
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用BM25检索文档
        
        Args:
            query: 查询文本
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表
        """
        start_time = time.time()
        
        if not self.bm25:
            return []
        
        # 分词查询
        tokenized_query = query.split()
        
        # 计算BM25分数
        scores = self.bm25.get_scores(tokenized_query)
        
        # 获取top_k结果
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        # 构建结果
        results = []
        for idx in top_indices:
            if idx < len(self.documents):
                doc = self.documents[idx].copy()
                doc['score'] = float(scores[idx])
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
