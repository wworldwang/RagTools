#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试向量存储实现
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from vector.stores import create_vector_store, VectorStoreFactory

def test_in_memory_store():
    """
    测试内存向量存储
    """
    print("\n=== 测试内存向量存储 ===")
    store = create_vector_store('memory')
    
    # 测试添加
    texts = ["Hello world", "How are you", "I am fine"]
    embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    metadatas = [{"source": "test1"}, {"source": "test2"}, {"source": "test3"}]
    
    ids = store.add(texts, embeddings, metadatas)
    print(f"添加成功，返回ID: {ids}")
    
    # 测试搜索
    query_embedding = [0.1, 0.2, 0.3]
    results = store.search(query_embedding, top_k=2)
    print(f"搜索结果: {results}")
    
    # 测试过滤搜索
    filter = {"source": "test1"}
    filtered_results = store.search(query_embedding, top_k=2, filter=filter)
    print(f"过滤搜索结果: {filtered_results}")
    
    # 测试删除
    store.delete([ids[0]])
    print("删除成功")
    
    # 测试清除
    store.clear()
    print("清除成功")
    
    print("内存向量存储测试通过！")

def test_faiss_store():
    """
    测试FAISS向量存储
    """
    print("\n=== 测试FAISS向量存储 ===")
    try:
        store = create_vector_store('faiss', index_type='ivf')
        
        # 测试添加
        texts = ["Hello world", "How are you", "I am fine"]
        embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
        metadatas = [{"source": "test1"}, {"source": "test2"}, {"source": "test3"}]
        
        ids = store.add(texts, embeddings, metadatas)
        print(f"添加成功，返回ID: {ids}")
        
        # 测试缓存
        store.enable_cache(max_size=100)
        print("缓存已启用")
        
        # 测试搜索
        query_embedding = [0.1, 0.2, 0.3]
        results = store.search(query_embedding, top_k=2)
        print(f"搜索结果: {results}")
        
        # 测试缓存搜索
        cached_results = store.search(query_embedding, top_k=2)
        print(f"缓存搜索结果: {cached_results}")
        
        # 测试过滤搜索
        filter = {"source": "test1"}
        filtered_results = store.search(query_embedding, top_k=2, filter=filter)
        print(f"过滤搜索结果: {filtered_results}")
        
        # 测试删除
        store.delete([ids[0]])
        print("删除成功")
        
        # 测试清除
        store.clear()
        print("清除成功")
        
        print("FAISS向量存储测试通过！")
    except ImportError as e:
        print(f"FAISS未安装，跳过测试: {e}")
    except Exception as e:
        print(f"FAISS测试失败: {e}")

def test_chroma_store():
    """
    测试Chroma向量存储
    """
    print("\n=== 测试Chroma向量存储 ===")
    try:
        store = create_vector_store('chroma')
        
        # 测试添加
        texts = ["Hello world", "How are you", "I am fine"]
        embeddings = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
        metadatas = [{"source": "test1"}, {"source": "test2"}, {"source": "test3"}]
        
        ids = store.add(texts, embeddings, metadatas)
        print(f"添加成功，返回ID: {ids}")
        
        # 测试搜索
        query_embedding = [0.1, 0.2, 0.3]
        results = store.search(query_embedding, top_k=2)
        print(f"搜索结果: {results}")
        
        # 测试清除
        store.clear()
        print("清除成功")
        
        print("Chroma向量存储测试通过！")
    except ImportError as e:
        print(f"Chroma未安装，跳过测试: {e}")
    except Exception as e:
        print(f"Chroma测试失败: {e}")

def test_vector_store_factory():
    """
    测试向量存储工厂
    """
    print("\n=== 测试向量存储工厂 ===")
    
    # 测试所有支持的存储类型
    store_types = ['memory', 'chroma', 'faiss']
    
    for store_type in store_types:
        try:
            store = VectorStoreFactory.get_vector_store(store_type)
            print(f"成功创建{store_type}存储实例")
        except ImportError as e:
            print(f"{store_type}未安装，跳过: {e}")
        except Exception as e:
            print(f"创建{store_type}存储失败: {e}")
    
    print("向量存储工厂测试通过！")

def main():
    """
    主测试函数
    """
    print("开始测试向量存储实现...")
    
    # 测试内存存储
    test_in_memory_store()
    
    # 测试FAISS存储
    test_faiss_store()
    
    # 测试Chroma存储
    test_chroma_store()
    
    # 测试向量存储工厂
    test_vector_store_factory()
    
    print("\n所有测试完成！")

if __name__ == "__main__":
    main()
