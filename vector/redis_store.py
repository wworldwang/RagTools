#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Redis向量存储实现
"""

from typing import List, Dict, Any, Optional
from .base import BaseVectorStore

class RedisVectorStore(BaseVectorStore):
    def __init__(self, index_name: str = 'rag-index', host: str = 'localhost', port: int = 6379, password: str = '', db: int = 0):
        super().__init__()
        try:
            import redis
            self.redis = redis.Redis(
                host=host,
                port=port,
                password=password,
                db=db
            )
            self.index_name = index_name
            self.prefix = f"rag:{index_name}:"
            
            # 检查连接
            self.redis.ping()
        except ImportError:
            raise ImportError("Please install redis: pip install redis")
    
    def add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, ids: List[str] = None) -> List[str]:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        if ids is None:
            ids = [f"id_{i}" for i in range(len(texts))]
        
        for text, embedding, metadata, doc_id in zip(texts, embeddings, metadatas, ids):
            # 存储向量
            vector_key = f"{self.prefix}vector:{doc_id}"
            self.redis.set(vector_key, str(embedding))
            
            # 存储文本
            text_key = f"{self.prefix}text:{doc_id}"
            self.redis.set(text_key, text)
            
            # 存储元数据
            metadata_key = f"{self.prefix}metadata:{doc_id}"
            self.redis.set(metadata_key, str(metadata))
            
            # 添加到索引
            index_key = f"{self.prefix}index"
            self.redis.sadd(index_key, doc_id)
        
        self._update_operation_stats()
        return ids
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        # 获取所有文档ID
        index_key = f"{self.prefix}index"
        doc_ids = self.redis.smembers(index_key)
        
        if not doc_ids:
            return []
        
        # 计算相似度
        similarities = []
        for doc_id in doc_ids:
            doc_id_str = doc_id.decode('utf-8')
            
            # 获取向量
            vector_key = f"{self.prefix}vector:{doc_id_str}"
            vector_str = self.redis.get(vector_key)
            if not vector_str:
                continue
            
            # 解析向量
            try:
                vector = eval(vector_str.decode('utf-8'))
                # 计算余弦相似度
                similarity = self._cosine_similarity(query_embedding, vector)
                
                # 应用过滤
                if filter:
                    metadata_key = f"{self.prefix}metadata:{doc_id_str}"
                    metadata_str = self.redis.get(metadata_key)
                    if metadata_str:
                        metadata = eval(metadata_str.decode('utf-8'))
                        if not self._match_filter(metadata, filter):
                            continue
                
                similarities.append((doc_id_str, similarity))
            except:
                pass
        
        # 排序并获取top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        top_similarities = similarities[:top_k]
        
        # 构建结果
        results = []
        for doc_id, similarity in top_similarities:
            text_key = f"{self.prefix}text:{doc_id}"
            metadata_key = f"{self.prefix}metadata:{doc_id}"
            
            text = self.redis.get(text_key).decode('utf-8') if self.redis.exists(text_key) else ""
            metadata_str = self.redis.get(metadata_key)
            metadata = eval(metadata_str.decode('utf-8')) if metadata_str else {}
            
            results.append({
                'id': doc_id,
                'text': text,
                'score': similarity,
                'metadata': metadata
            })
        
        self._update_operation_stats()
        return results
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """
        计算余弦相似度
        """
        import numpy as np
        vec1_np = np.array(vec1)
        vec2_np = np.array(vec2)
        
        norm1 = np.linalg.norm(vec1_np)
        norm2 = np.linalg.norm(vec2_np)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return np.dot(vec1_np, vec2_np) / (norm1 * norm2)
    
    def _match_filter(self, metadata: Dict[str, Any], filter: Dict[str, Any]) -> bool:
        """
        检查元数据是否匹配过滤条件
        """
        for key, value in filter.items():
            if metadata.get(key) != value:
                return False
        return True
    
    def delete(self, ids: List[str]) -> None:
        for doc_id in ids:
            # 删除向量
            vector_key = f"{self.prefix}vector:{doc_id}"
            self.redis.delete(vector_key)
            
            # 删除文本
            text_key = f"{self.prefix}text:{doc_id}"
            self.redis.delete(text_key)
            
            # 删除元数据
            metadata_key = f"{self.prefix}metadata:{doc_id}"
            self.redis.delete(metadata_key)
            
            # 从索引中移除
            index_key = f"{self.prefix}index"
            self.redis.srem(index_key, doc_id)
        
        self._update_operation_stats()
    
    def clear(self) -> None:
        # 获取所有文档ID
        index_key = f"{self.prefix}index"
        doc_ids = self.redis.smembers(index_key)
        
        # 删除所有文档
        for doc_id in doc_ids:
            doc_id_str = doc_id.decode('utf-8')
            vector_key = f"{self.prefix}vector:{doc_id_str}"
            text_key = f"{self.prefix}text:{doc_id_str}"
            metadata_key = f"{self.prefix}metadata:{doc_id_str}"
            
            self.redis.delete(vector_key, text_key, metadata_key)
        
        # 清空索引
        self.redis.delete(index_key)
        
        self._update_operation_stats()
