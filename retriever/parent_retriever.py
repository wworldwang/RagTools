"""
父文档检索器
"""

import time
from typing import List, Dict, Any
from .retrievers import BaseRetriever

class ParentRetriever(BaseRetriever):
    """
    父文档检索器，检索子文档后返回父文档
    """
    def __init__(self, child_retriever: BaseRetriever, parent_map: Dict[str, str] = None):
        """
        初始化父文档检索器
        
        Args:
            child_retriever: 子文档检索器
            parent_map: 子文档ID到父文档ID的映射
        """
        self.child_retriever = child_retriever
        self.parent_map = parent_map or {}
        self.child_documents = []
        self.parent_documents = []
    
    def add_child_documents(self, documents: List[Dict[str, Any]]):
        """
        添加子文档
        
        Args:
            documents: 子文档列表
        """
        self.child_documents = documents
        
        # 如果有嵌入器，添加到向量存储
        if hasattr(self.child_retriever, 'vector_store'):
            for doc in documents:
                self.child_retriever.vector_store.add(doc)
    
    def add_parent_documents(self, documents: List[Dict[str, Any]]):
        """
        添加父文档
        
        Args:
            documents: 父文档列表
        """
        self.parent_documents = documents
    
    def build_parent_map(self, child_to_parent: Dict[str, str]):
        """
        构建子文档到父文档的映射
        
        Args:
            child_to_parent: 子文档ID到父文档ID的映射
        """
        self.parent_map = child_to_parent
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        检索子文档并返回父文档
        
        Args:
            query: 查询文本
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表（父文档）
        """
        start_time = time.time()
        
        # 检索子文档
        child_results = self.child_retriever.retrieve(query, top_k, **kwargs)
        
        if not child_results:
            return []
        
        # 获取父文档
        parent_results = []
        seen_parents = set()
        
        for child_doc in child_results:
            child_id = child_doc['id']
            
            # 获取父文档ID
            parent_id = self.parent_map.get(child_id, child_id)
            
            # 避免重复
            if parent_id in seen_parents:
                continue
            seen_parents.add(parent_id)
            
            # 查找父文档
            parent_doc = self._find_parent_document(parent_id)
            if parent_doc:
                parent_result = parent_doc.copy()
                parent_result['score'] = child_doc['score']
                parent_result['child_id'] = child_id
                parent_results.append(parent_result)
        
        end_time = time.time()
        self.last_retrieve_time = end_time - start_time
        
        return parent_results[:top_k]
    
    def _find_parent_document(self, parent_id: str) -> Dict[str, Any]:
        """
        查找父文档
        
        Args:
            parent_id: 父文档ID
            
        Returns:
            父文档
        """
        for doc in self.parent_documents:
            if doc['id'] == parent_id:
                return doc
        return None
    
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
