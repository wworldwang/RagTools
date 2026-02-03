#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pinecone向量存储实现
"""

from typing import List, Dict, Any, Optional
from .base import BaseVectorStore

class PineconeVectorStore(BaseVectorStore):
    def __init__(self, index_name: str, api_key: str, environment: str):
        super().__init__()
        try:
            import pinecone
            pinecone.init(api_key=api_key, environment=environment)
            self.index = pinecone.Index(index_name)
        except ImportError:
            raise ImportError("Please install pinecone-client: pip install pinecone-client")
    
    def add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, ids: List[str] = None) -> List[str]:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        if ids is None:
            ids = [f"id_{i}" for i in range(len(texts))]
        
        vectors = []
        for i, (text, embedding, metadata, vector_id) in enumerate(zip(texts, embeddings, metadatas, ids)):
            metadata['text'] = text
            vectors.append((vector_id, embedding, metadata))
        
        self.index.upsert(vectors=vectors)
        self._update_operation_stats()
        
        return ids
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
            filter=filter
        )
        
        output = []
        for match in results['matches']:
            output.append({
                'id': match['id'],
                'text': match['metadata'].get('text', ''),
                'score': float(match['score']),
                'metadata': {k: v for k, v in match['metadata'].items() if k != 'text'}
            })
        
        self._update_operation_stats()
        return output
    
    def delete(self, ids: List[str]) -> None:
        self.index.delete(ids=ids)
        self._update_operation_stats()
    
    def clear(self) -> None:
        # Pinecone doesn't support clearing an index directly
        # You would typically delete and recreate the index
        pass
        self._update_operation_stats()
