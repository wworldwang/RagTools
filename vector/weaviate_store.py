#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Weaviate向量存储实现
"""

from typing import List, Dict, Any, Optional
from .base import BaseVectorStore

class WeaviateVectorStore(BaseVectorStore):
    def __init__(self, collection_name: str = 'rag-collection', url: str = 'http://localhost:8080'):
        super().__init__()
        try:
            import weaviate
            self.client = weaviate.Client(url=url)
            self.collection_name = collection_name
            
            # Check if collection exists, create if not
            if not self.client.schema.contains(self._get_schema()):
                self.client.schema.create(self._get_schema())
        except ImportError:
            raise ImportError("Please install weaviate-client: pip install weaviate-client")
    
    def _get_schema(self):
        """
        获取Weaviate模式
        """
        return {
            "classes": [{
                "class": self.collection_name,
                "properties": [
                    {
                        "name": "text",
                        "dataType": ["text"]
                    },
                    {
                        "name": "metadata",
                        "dataType": ["object"]
                    }
                ],
                "vectorizer": "none",
                "vectorIndexConfig": {
                    "distance": "cosine"
                }
            }]
        }
    
    def add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, ids: List[str] = None) -> List[str]:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        if ids is None:
            ids = [f"id_{i}" for i in range(len(texts))]
        
        for text, embedding, metadata, obj_id in zip(texts, embeddings, metadatas, ids):
            self.client.data_object.create(
                class_name=self.collection_name,
                data_object={
                    "text": text,
                    "metadata": metadata
                },
                vector=embedding,
                uuid=obj_id
            )
        
        self._update_operation_stats()
        return ids
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        where_filter = None
        if filter:
            where_filter = self._build_weaviate_filter(filter)
        
        results = self.client.query.get(
            class_name=self.collection_name,
            properties=["text", "metadata"]
        ).with_near_vector({
            "vector": query_embedding
        }).with_limit(top_k).with_additional(["distance"])
        
        if where_filter:
            results = results.with_where(where_filter)
        
        result = results.do()
        
        output = []
        if result.get('data', {}).get('Get', {}).get(self.collection_name):
            for item in result['data']['Get'][self.collection_name]:
                output.append({
                    'id': item['_additional']['id'],
                    'text': item['text'],
                    'score': 1.0 - float(item['_additional']['distance']),
                    'metadata': item['metadata']
                })
        
        self._update_operation_stats()
        return output
    
    def _build_weaviate_filter(self, filter: Dict[str, Any]) -> Dict[str, Any]:
        """
        构建Weaviate过滤条件
        """
        # 简单的过滤条件构建
        # 实际使用中可能需要更复杂的逻辑
        return {
            "path": ["metadata", list(filter.keys())[0]],
            "operator": "Equal",
            "valueString": str(list(filter.values())[0])
        }
    
    def delete(self, ids: List[str]) -> None:
        for obj_id in ids:
            self.client.data_object.delete(
                uuid=obj_id,
                class_name=self.collection_name
            )
        
        self._update_operation_stats()
    
    def clear(self) -> None:
        # 删除并重新创建集合
        if self.client.schema.contains(self._get_schema()):
            self.client.schema.delete_class(self.collection_name)
        self.client.schema.create(self._get_schema())
        
        self._update_operation_stats()
