#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
向量存储模块 - 向后兼容入口
"""

from .base import BaseVectorStore, VectorStoreFactory, create_vector_store
from .memory_store import InMemoryVectorStore
from .chroma_store import ChromaVectorStore
from .faiss_store import FAISSVectorStore
from .pinecone_store import PineconeVectorStore
from .qdrant_store import QdrantVectorStore
from .weaviate_store import WeaviateVectorStore
from .milvus_store import MilvusVectorStore
from .elasticsearch_store import ElasticsearchVectorStore
from .redis_store import RedisVectorStore

__all__ = [
    "BaseVectorStore",
    "VectorStoreFactory",
    "create_vector_store",
    "InMemoryVectorStore",
    "ChromaVectorStore",
    "FAISSVectorStore",
    "PineconeVectorStore",
    "QdrantVectorStore",
    "WeaviateVectorStore",
    "MilvusVectorStore",
    "ElasticsearchVectorStore",
    "RedisVectorStore"
]
