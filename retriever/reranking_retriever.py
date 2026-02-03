"""
重排序检索器
"""

import time
from typing import List, Dict, Any
from .retrievers import BaseRetriever

class RerankingRetriever(BaseRetriever):
    """
    重排序检索器，先检索后重排序
    """
    def __init__(self, base_retriever: BaseRetriever, reranker):
        """
        初始化重排序检索器
        
        Args:
            base_retriever: 基础检索器
            reranker: 重排序器
        """
        self.base_retriever = base_retriever
        self.reranker = reranker
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        检索并重排序文档
        
        Args:
            query: 查询文本
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表
        """
        start_time = time.time()
        
        # 先检索更多文档
        retrieval_top_k = kwargs.get('retrieval_top_k', top_k * 3)
        initial_results = self.base_retriever.retrieve(query, retrieval_top_k, **kwargs)
        
        if not initial_results:
            return []
        
        # 使用重排序器重新排序
        reranked_results = self.reranker.rerank(query, initial_results, top_k)
        
        end_time = time.time()
        self.last_retrieve_time = end_time - start_time
        
        return reranked_results
    
    def batch_retrieve(self, queries: List[str], top_k: int = 5) -> List[List[Dict[str, Any]]]:
        """
        批量检索并重排序
        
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
