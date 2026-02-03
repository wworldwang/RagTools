#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qdrant向量存储实现
"""

from typing import List, Dict, Any, Optional
from .base import BaseVectorStore

class QdrantVectorStore(BaseVectorStore):
    def __init__(self, collection_name: str = 'rag-collection', url: str = 'http://localhost:6333'):
        super().__init__()
        try:
            from qdrant_client import QdrantClient
            self.client = QdrantClient(url=url)
            self.collection_name = collection_name
            
            # Check if collection exists, create if not
            collections = self.client.get_collections().collections
            collection_names = [col.name for col in collections]
            if collection_name not in collection_names:
                self.client.create_collection(
                    collection_name=collection_name,
                    vectors_config={"size": 768, "distance": "Cosine"}
                )
        except ImportError:
            raise ImportError("Please install qdrant-client: pip install qdrant-client")
    
    def add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, ids: List[str] = None) -> List[str]:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        points = []
        if ids is None:
            ids = [str(i) for i in range(len(texts))]
        
        for i, (text, embedding, metadata, point_id) in enumerate(zip(texts, embeddings, metadatas, ids)):
            metadata['text'] = text
            points.append({
                "id": point_id,
                "vector": embedding,
                "payload": metadata
            })
        
        self.client.upsert(collection_name=self.collection_name, points=points)
        self._update_operation_stats()
        
        return ids
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=query_embedding,
            limit=top_k,
            with_payload=True,
            query_filter=filter
        )
        
        output = []
        for result in results:
            payload = result.payload
            text = payload.pop('text', '')
            output.append({
                'id': str(result.id),
                'text': text,
                'score': float(result.score),
                'metadata': payload
            })
        
        self._update_operation_stats()
        return output
    
    def delete(self, ids: List[str]) -> None:
        # Convert string ids to integers if needed
        try:
            int_ids = [int(id) for id in ids]
        except ValueError:
            int_ids = [int(id.split('_')[-1]) for id in ids]
        self.client.delete(collection_name=self.collection_name, points_selector=int_ids)
        self._update_operation_stats()
    
    def clear(self) -> None:
        self.client.delete_collection(collection_name=self.collection_name)
        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={"size": 768, "distance": "Cosine"}
        )
        self._update_operation_stats()
