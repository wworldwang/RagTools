#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Chroma向量存储实现
"""

from typing import List, Dict, Any, Optional
from .base import BaseVectorStore

class ChromaVectorStore(BaseVectorStore):
    def __init__(self, collection_name: str = 'rag-collection', persist_directory: str = None):
        super().__init__()
        try:
            import chromadb
            from chromadb.config import Settings
            
            if persist_directory:
                self.client = chromadb.PersistentClient(
                    path=persist_directory,
                    settings=Settings(
                        chroma_db_impl="duckdb+parquet",
                        persist_directory=persist_directory
                    )
                )
            else:
                self.client = chromadb.Client()
            
            self.collection = self.client.get_or_create_collection(name=collection_name)
        except ImportError:
            raise ImportError("Please install chromadb: pip install chromadb")
    
    def add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, ids: List[str] = None) -> List[str]:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        if ids is None:
            ids = [f"id_{i}" for i in range(len(texts))]
        
        self.collection.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        
        self._update_operation_stats()
        return ids
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter
        )
        
        output = []
        for i in range(len(results['documents'][0])):
            output.append({
                'id': results['ids'][0][i],
                'text': results['documents'][0][i],
                'score': float(results['distances'][0][i]),
                'metadata': results['metadatas'][0][i]
            })
        
        self._update_operation_stats()
        return output
    
    def delete(self, ids: List[str]) -> None:
        self.collection.delete(ids=ids)
        self._update_operation_stats()
    
    def clear(self) -> None:
        self.collection.delete()
        self._update_operation_stats()
