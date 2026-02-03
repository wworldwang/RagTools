#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
FAISS向量存储实现
"""

from typing import List, Dict, Any, Optional
import numpy as np
from .base import BaseVectorStore

class FAISSVectorStore(BaseVectorStore):
    def __init__(self, index_name: str = 'rag-index', index_type: str = 'flat', nlist: int = 128, nprobe: int = 10):
        super().__init__()
        try:
            import faiss
            self.faiss = faiss
            self.index = None
            self.texts = []
            self.metadatas = []
            self.ids = []
            self.embeddings = []  # 添加embeddings存储，用于删除操作
            self.index_type = index_type
            self.nlist = nlist
            self.nprobe = nprobe
            self.cache_enabled = False
            self.cache = {}
        except ImportError:
            raise ImportError("Please install faiss-cpu: pip install faiss-cpu")
    
    def add(self, texts: List[str], embeddings: List[List[float]], metadatas: List[Dict[str, Any]] = None, ids: List[str] = None) -> List[str]:
        if metadatas is None:
            metadatas = [{} for _ in texts]
        
        if ids is None:
            ids = [f"id_{len(self.ids) + i}" for i in range(len(texts))]
        
        if not self.index:
            dimension = len(embeddings[0])
            if self.index_type == 'ivf':
                # 使用IVF索引，速度更快
                self.index = self.faiss.IndexIVFFlat(
                    self.faiss.IndexFlatL2(dimension),
                    dimension,
                    self.nlist,
                    self.faiss.METRIC_L2
                )
                # 训练索引
                embeddings_np = np.array(embeddings).astype('float32')
                self.index.train(embeddings_np)
            else:
                # 使用Flat索引，精度更高
                self.index = self.faiss.IndexFlatL2(dimension)
        
        embeddings_np = np.array(embeddings).astype('float32')
        self.index.add(embeddings_np)
        
        self.texts.extend(texts)
        self.metadatas.extend(metadatas)
        self.ids.extend(ids)
        self.embeddings.extend(embeddings)
        
        self._update_operation_stats()
        return ids
    
    def search(self, query_embedding: List[float], top_k: int = 5, 
               filter: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        if not self.index:
            return []
        
        # 生成缓存键
        cache_key = f"search_{hash(tuple(query_embedding))}_{top_k}_{hash(str(filter))}"
        
        # 检查缓存
        if self.cache_enabled and cache_key in self.cache:
            return self.cache[cache_key]
        
        # 设置nprobe参数（对于IVF索引）
        if hasattr(self.index, 'nprobe'):
            self.index.nprobe = self.nprobe
        
        query_np = np.array([query_embedding]).astype('float32')
        distances, indices = self.index.search(query_np, top_k * 2)  # 获取更多结果用于过滤
        
        results = []
        for i, idx in enumerate(indices[0]):
            if idx < len(self.texts):
                # 应用过滤
                if filter:
                    match = True
                    for key, value in filter.items():
                        if self.metadatas[idx].get(key) != value:
                            match = False
                            break
                    if not match:
                        continue
                
                results.append({
                    'id': self.ids[idx],
                    'text': self.texts[idx],
                    'score': float(distances[0][i]),
                    'metadata': self.metadatas[idx]
                })
        
        # 重新排序并返回top_k
        results.sort(key=lambda x: x['score'])
        
        # 缓存结果
        if self.cache_enabled:
            # 限制缓存大小
            if len(self.cache) >= getattr(self, 'cache_max_size', 1000):
                # 删除最旧的缓存项
                oldest_key = next(iter(self.cache))
                del self.cache[oldest_key]
            self.cache[cache_key] = results[:top_k]
        
        self._update_operation_stats()
        return results[:top_k]
    
    def enable_cache(self, max_size: int = 1000):
        """
        启用缓存
        """
        self.cache_enabled = True
        self.cache_max_size = max_size
    
    def disable_cache(self):
        """
        禁用缓存
        """
        self.cache_enabled = False
        self.cache.clear()
    
    def clear_cache(self):
        """
        清除缓存
        """
        self.cache.clear()
    
    def delete(self, ids: List[str]) -> None:
        # FAISS doesn't support direct deletion, so we need to rebuild the index
        new_texts = []
        new_metadatas = []
        new_ids = []
        new_embeddings = []
        
        for text, metadata, id, embedding in zip(self.texts, self.metadatas, self.ids, self.embeddings):
            if id not in ids:
                new_texts.append(text)
                new_metadatas.append(metadata)
                new_ids.append(id)
                new_embeddings.append(embedding)
        
        self.texts = new_texts
        self.metadatas = new_metadatas
        self.ids = new_ids
        self.embeddings = new_embeddings
        
        # Rebuild index
        if new_embeddings:
            dimension = len(new_embeddings[0])
            self.index = self.faiss.IndexFlatL2(dimension)
            self.index.add(np.array(new_embeddings).astype('float32'))
        else:
            self.index = None
        
        self._update_operation_stats()
    
    def clear(self) -> None:
        self.index = None
        self.texts = []
        self.metadatas = []
        self.ids = []
        self.embeddings = []
        
        self._update_operation_stats()
