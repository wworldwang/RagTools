#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基础向量存储接口和工厂类
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional
import time
import uuid

class BaseVectorStore(ABC):
    def __init__(self):
        self.last_operation_time = 0
        self.operation_count = 0
    
    @abstractmethod
    def add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, ids: List[str] = None) -> List[str]:
        """
        添加文档和嵌入
        
        Args:
            texts: 文本列表
            embeddings: 嵌入向量列表
            metadatas: 元数据列表
            ids: 文档ID列表
            
        Returns:
            文档ID列表
        """
        pass
    
    def batch_add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, 
                  batch_size: int = 100) -> List[str]:
        """
        批量添加文档
        
        Args:
            texts: 文本列表
            embeddings: 嵌入向量列表
            metadatas: 元数据列表
            batch_size: 批量大小
            
        Returns:
            文档ID列表
        """
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        all_ids = []
        for i in range(0, len(texts), batch_size):
            end = min(i + batch_size, len(texts))
            batch_texts = texts[i:end]
            batch_embeddings = embeddings[i:end]
            batch_metadatas = metadatas[i:end]
            batch_ids = self.add(batch_texts, batch_embeddings, batch_metadatas)
            all_ids.extend(batch_ids)
        
        return all_ids
    
    @abstractmethod
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        搜索相关文档
        
        Args:
            query_embedding: 查询嵌入向量
            top_k: 返回的文档数量
            filter: 过滤条件
            
        Returns:
            搜索结果列表
        """
        pass
    
    @abstractmethod
    def delete(self, ids: List[str]) -> None:
        """
        删除文档
        
        Args:
            ids: 文档ID列表
        """
        pass
    
    @abstractmethod
    def clear(self) -> None:
        """
        清空存储
        """
        pass
    
    def get_stats(self) -> Dict[str, Any]:
        """
        获取存储统计信息
        
        Returns:
            统计信息字典
        """
        return {
            "last_operation_time": self.last_operation_time,
            "operation_count": self.operation_count
        }
    
    def _generate_ids(self, count: int) -> List[str]:
        """
        生成文档ID
        
        Args:
            count: ID数量
            
        Returns:
            ID列表
        """
        return [f"doc_{uuid.uuid4().hex[:8]}" for _ in range(count)]
    
    def _update_operation_stats(self):
        """
        更新操作统计信息
        """
        self.last_operation_time = time.time()
        self.operation_count += 1

class VectorStoreFactory:
    @staticmethod
    def get_vector_store(store_type: str, **kwargs) -> BaseVectorStore:
        if store_type == 'memory':
            from .memory_store import InMemoryVectorStore
            return InMemoryVectorStore(**kwargs)
        elif store_type == 'chroma':
            from .chroma_store import ChromaVectorStore
            return ChromaVectorStore(**kwargs)
        elif store_type == 'faiss':
            from .faiss_store import FAISSVectorStore
            return FAISSVectorStore(**kwargs)
        elif store_type == 'pinecone':
            from .pinecone_store import PineconeVectorStore
            return PineconeVectorStore(**kwargs)
        elif store_type == 'qdrant':
            from .qdrant_store import QdrantVectorStore
            return QdrantVectorStore(**kwargs)
        elif store_type == 'weaviate':
            from .weaviate_store import WeaviateVectorStore
            return WeaviateVectorStore(**kwargs)
        elif store_type == 'milvus':
            from .milvus_store import MilvusVectorStore
            return MilvusVectorStore(**kwargs)
        elif store_type == 'elasticsearch':
            from .elasticsearch_store import ElasticsearchVectorStore
            return ElasticsearchVectorStore(**kwargs)
        elif store_type == 'redis':
            from .redis_store import RedisVectorStore
            return RedisVectorStore(**kwargs)
        else:
            raise ValueError(f"Unknown vector store type: {store_type}")

def create_vector_store(store_type: str, **kwargs) -> BaseVectorStore:
    """
    创建向量存储实例
    
    Args:
        store_type: 存储类型
        **kwargs: 存储参数
        
    Returns:
        向量存储实例
    """
    return VectorStoreFactory.get_vector_store(store_type, **kwargs)
