#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
内存向量存储实现
"""

from typing import List, Dict, Any, Optional
import numpy as np
from .base import BaseVectorStore

class InMemoryVectorStore(BaseVectorStore):
    def __init__(self):
        super().__init__()
        self.texts = []
        self.embeddings = []
        self.metadatas = []
        self.ids = []
        self.id_counter = 0
    
    def add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, ids: List[str] = None) -> List[str]:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        if ids is None:
            ids = [str(self.id_counter + i) for i in range(len(texts))]
        
        for text, embedding, metadata, id in zip(texts, embeddings, metadatas, ids):
            self.texts.append(text)
            self.embeddings.append(embedding)
            self.metadatas.append(metadata)
            self.ids.append(id)
        
        self.id_counter += len(texts)
        self._update_operation_stats()
        
        return ids
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if not self.embeddings:
            return []
        
        # 应用过滤
        filtered_indices = []
        if filter:
            for i, metadata in enumerate(self.metadatas):
                match = True
                for key, value in filter.items():
                    if metadata.get(key) != value:
                        match = False
                        break
                if match:
                    filtered_indices.append(i)
        else:
            filtered_indices = list(range(len(self.embeddings)))
        
        if not filtered_indices:
            return []
        
        # 计算余弦相似度
        query_vec = np.array(query_embedding)
        embeddings_matrix = np.array([self.embeddings[i] for i in filtered_indices])
        similarities = np.dot(embeddings_matrix, query_vec) / (
            np.linalg.norm(embeddings_matrix, axis=1) * np.linalg.norm(query_vec)
        )
        
        # 排序并获取top_k
        sorted_filtered_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in sorted_filtered_indices:
            original_idx = filtered_indices[idx]
            results.append({
                'id': self.ids[original_idx],
                'text': self.texts[original_idx],
                'score': float(similarities[idx]),
                'metadata': self.metadatas[original_idx]
            })
        
        self._update_operation_stats()
        return results
    
    def delete(self, ids: List[str]) -> None:
        new_texts = []
        new_embeddings = []
        new_metadatas = []
        new_ids = []
        
        for text, embedding, metadata, id in zip(self.texts, self.embeddings, self.metadatas, self.ids):
            if id not in ids:
                new_texts.append(text)
                new_embeddings.append(embedding)
                new_metadatas.append(metadata)
                new_ids.append(id)
        
        self.texts = new_texts
        self.embeddings = new_embeddings
        self.metadatas = new_metadatas
        self.ids = new_ids
        
        self._update_operation_stats()
    
    def clear(self) -> None:
        self.texts = []
        self.embeddings = []
        self.metadatas = []
        self.ids = []
        self.id_counter = 0
        
        self._update_operation_stats()
