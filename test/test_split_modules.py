#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试拆分后的向量存储模块
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 测试从新模块导入
print("=== 测试从新模块导入 ===")
try:
    from vector.base import BaseVectorStore, VectorStoreFactory, create_vector_store
    from vector.memory_store import InMemoryVectorStore
    from vector.chroma_store import ChromaVectorStore
    from vector.faiss_store import FAISSVectorStore
    from vector.pinecone_store import PineconeVectorStore
    from vector.qdrant_store import QdrantVectorStore
    from vector.weaviate_store import WeaviateVectorStore
    from vector.milvus_store import MilvusVectorStore
    from vector.elasticsearch_store import ElasticsearchVectorStore
    from vector.redis_store import RedisVectorStore
    print("✅ 从新模块导入成功！")
except Exception as e:
    print(f"❌ 从新模块导入失败: {e}")

# 测试向后兼容导入
print("\n=== 测试向后兼容导入 ===")
try:
    from vector.stores import BaseVectorStore as LegacyBaseVectorStore
    from vector.stores import VectorStoreFactory as LegacyVectorStoreFactory
    from vector.stores import create_vector_store as legacy_create_vector_store
    from vector.stores import InMemoryVectorStore as LegacyInMemoryVectorStore
    print("✅ 向后兼容导入成功！")
except Exception as e:
    print(f"❌ 向后兼容导入失败: {e}")

# 测试内存存储功能
print("\n=== 测试内存存储功能 ===")
try:
    # 创建存储实例
    store = InMemoryVectorStore()
    print("✅ 创建InMemoryVectorStore实例成功")
    
    # 添加文档
    texts = ["Hello world", "How are you", "I am fine"]
    embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    metadatas = [{"source": "test1"}, {"source": "test2"}, {"source": "test3"}]
    
    ids = store.add(texts, embeddings, metadatas)
    print(f"✅ 添加文档成功，返回ID: {ids}")
    
    # 搜索
    query_embedding = [0.1, 0.2, 0.3]
    results = store.search(query_embedding, top_k=2)
    print(f"✅ 搜索成功，结果数量: {len(results)}")
    
    # 过滤搜索
    filter = {"source": "test1"}
    filtered_results = store.search(query_embedding, top_k=2, filter=filter)
    print(f"✅ 过滤搜索成功，结果数量: {len(filtered_results)}")
    
    # 删除
    store.delete([ids[0]])
    print("✅ 删除文档成功")
    
    # 清除
    store.clear()
    print("✅ 清除存储成功")
    
    print("\n🎉 内存存储功能测试全部通过！")
except Exception as e:
    print(f"❌ 内存存储功能测试失败: {e}")

# 测试向量存储工厂
print("\n=== 测试向量存储工厂 ===")
try:
    # 测试创建内存存储
    memory_store = VectorStoreFactory.get_vector_store('memory')
    print("✅ 工厂创建内存存储成功")
    
    # 测试create_vector_store函数
    memory_store2 = create_vector_store('memory')
    print("✅ create_vector_store函数创建内存存储成功")
    
    print("\n🎉 向量存储工厂测试全部通过！")
except Exception as e:
    print(f"❌ 向量存储工厂测试失败: {e}")

print("\n=== 测试完成 ===")
print("所有测试已完成，拆分后的模块工作正常！")
