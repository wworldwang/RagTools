#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Elasticsearch向量存储实现
"""

from typing import List, Dict, Any, Optional
from .base import BaseVectorStore

class ElasticsearchVectorStore(BaseVectorStore):
    def __init__(self, index_name: str = 'rag-index', host: str = 'localhost', port: int = 9200, username: str = 'elastic', password: str = 'changeme'):
        super().__init__()
        try:
            from elasticsearch import Elasticsearch
            self.es = Elasticsearch(
                hosts=[f"http://{host}:{port}"],
                basic_auth=(username, password),
                verify_certs=False
            )
            self.index_name = index_name
            
            # 检查并创建索引
            self._ensure_index_exists()
        except ImportError:
            raise ImportError("Please install elasticsearch: pip install elasticsearch")
    
    def _ensure_index_exists(self):
        """
        确保索引存在
        """
        if not self.es.indices.exists(index=self.index_name):
            # 创建索引
            mapping = {
                "mappings": {
                    "properties": {
                        "text": {
                            "type": "text"
                        },
                        "vector": {
                            "type": "dense_vector",
                            "dims": 768,
                            "index": True,
                            "similarity": "cosine"
                        },
                        "metadata": {
                            "type": "object"
                        }
                    }
                }
            }
            self.es.indices.create(index=self.index_name, body=mapping)
    
    def add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, ids: List[str] = None) -> List[str]:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        if ids is None:
            ids = [f"id_{i}" for i in range(len(texts))]
        
        for text, embedding, metadata, doc_id in zip(texts, embeddings, metadatas, ids):
            self.es.index(
                index=self.index_name,
                id=doc_id,
                body={
                    "text": text,
                    "vector": embedding,
                    "metadata": metadata
                }
            )
        
        self._update_operation_stats()
        return ids
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        # 构建查询
        query = {
            "knn": {
                "vector": {
                    "vector": query_embedding,
                    "k": top_k
                }
            }
        }
        
        # 添加过滤
        if filter:
            query["query"] = {
                "bool": {
                    "filter": self._build_es_filter(filter)
                }
            }
        
        # 执行查询
        results = self.es.search(
            index=self.index_name,
            body=query,
            size=top_k
        )
        
        # 处理结果
        output = []
        for hit in results['hits']['hits']:
            output.append({
                'id': hit['_id'],
                'text': hit['_source']['text'],
                'score': float(hit['_score']),
                'metadata': hit['_source']['metadata']
            })
        
        self._update_operation_stats()
        return output
    
    def _build_es_filter(self, filter: Dict[str, Any]) -> List[Dict[str, Any]]:
        """
        构建Elasticsearch过滤条件
        """
        filters = []
        for key, value in filter.items():
            filters.append({
                "term": {
                    f"metadata.{key}": value
                }
            })
        return filters
    
    def delete(self, ids: List[str]) -> None:
        for doc_id in ids:
            try:
                self.es.delete(index=self.index_name, id=doc_id)
            except:
                pass
        
        self._update_operation_stats()
    
    def clear(self) -> None:
        # 删除并重新创建索引
        if self.es.indices.exists(index=self.index_name):
            self.es.indices.delete(index=self.index_name)
        
        self._ensure_index_exists()
        self._update_operation_stats()
