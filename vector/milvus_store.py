#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Milvus向量存储实现
"""

from typing import List, Dict, Any, Optional
from .base import BaseVectorStore

class MilvusVectorStore(BaseVectorStore):
    def __init__(self, collection_name: str = 'rag-collection', host: str = 'localhost', port: int = 19530):
        super().__init__()
        try:
            from pymilvus import connections, Collection, FieldSchema, CollectionSchema, DataType
            self.connections = connections
            self.Collection = Collection
            self.FieldSchema = FieldSchema
            self.CollectionSchema = CollectionSchema
            self.DataType = DataType
            
            # 连接到Milvus
            self.connections.connect("default", host=host, port=port)
            self.collection_name = collection_name
            
            # 检查并创建集合
            self._ensure_collection_exists()
        except ImportError:
            raise ImportError("Please install pymilvus: pip install pymilvus")
    
    def _ensure_collection_exists(self):
        """
        确保集合存在
        """
        from pymilvus import utility
        
        if not utility.has_collection(self.collection_name):
            # 定义字段
            id_field = self.FieldSchema(name="id", dtype=self.DataType.VARCHAR, max_length=100, is_primary=True)
            vector_field = self.FieldSchema(name="vector", dtype=self.DataType.FLOAT_VECTOR, dim=768)
            text_field = self.FieldSchema(name="text", dtype=self.DataType.VARCHAR, max_length=65535)
            metadata_field = self.FieldSchema(name="metadata", dtype=self.DataType.JSON)
            
            # 创建模式
            schema = self.CollectionSchema(
                fields=[id_field, vector_field, text_field, metadata_field],
                description="RAG collection"
            )
            
            # 创建集合
            collection = self.Collection(
                name=self.collection_name,
                schema=schema
            )
            
            # 创建索引
            index_params = {
                "metric_type": "COSINE",
                "index_type": "IVF_FLAT",
                "params": {"nlist": 128}
            }
            collection.create_index("vector", index_params)
    
    def add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, ids: List[str] = None) -> List[str]:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        if ids is None:
            ids = [f"id_{i}" for i in range(len(texts))]
        
        # 准备数据
        data = [
            ids,
            embeddings,
            texts,
            metadatas
        ]
        
        # 插入数据
        collection = self.Collection(self.collection_name)
        collection.insert(data)
        collection.flush()
        
        self._update_operation_stats()
        return ids
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        collection = self.Collection(self.collection_name)
        collection.load()
        
        # 构建搜索参数
        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 10}
        }
        
        # 构建过滤条件
        expr = None
        if filter:
            expr = self._build_milvus_filter(filter)
        
        # 搜索
        results = collection.search(
            data=[query_embedding],
            anns_field="vector",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["text", "metadata"]
        )
        
        # 处理结果
        output = []
        for hits in results:
            for hit in hits:
                output.append({
                    'id': hit.id,
                    'text': hit.entity.get("text", ""),
                    'score': float(hit.score),
                    'metadata': hit.entity.get("metadata", {})
                })
        
        collection.release()
        self._update_operation_stats()
        return output
    
    def _build_milvus_filter(self, filter: Dict[str, Any]) -> str:
        """
        构建Milvus过滤表达式
        """
        # 简单的过滤条件构建
        # 实际使用中可能需要更复杂的逻辑
        conditions = []
        for key, value in filter.items():
            if isinstance(value, str):
                conditions.append(f"metadata['{key}'] == '{value}'")
            else:
                conditions.append(f"metadata['{key}'] == {value}")
        
        return " and ".join(conditions) if conditions else None
    
    def delete(self, ids: List[str]) -> None:
        collection = self.Collection(self.collection_name)
        
        # 构建删除表达式
        id_list = "', '".join(ids)
        expr = f"id in ['{id_list}']"
        
        # 删除
        collection.delete(expr)
        collection.flush()
        
        self._update_operation_stats()
    
    def clear(self) -> None:
        from pymilvus import utility
        
        # 删除并重新创建集合
        if utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
        
        self._ensure_collection_exists()
        self._update_operation_stats()
