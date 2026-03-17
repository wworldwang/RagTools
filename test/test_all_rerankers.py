"""
测试所有重排序策略
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from reranker import (
    TFIDFReranker,
    BM25Reranker,
    SemanticReranker,
    DiversityReranker,
    MMRReranker,
    create_reranker
)

def create_test_documents():
    """创建测试文档"""
    return [
        {
            'id': 1,
            'text': 'Python是一种高级编程语言，由Guido van Rossum于1991年创建。它具有简单易学、语法清晰的特点。',
            'metadata': {'source': 'wikipedia', 'timestamp': 1705276800}
        },
        {
            'id': 2,
            'text': 'JavaScript是一种脚本语言，主要用于网页开发。它可以在浏览器中运行，也可以在服务器端使用Node.js。',
            'metadata': {'source': 'wikipedia', 'timestamp': 1705276900}
        },
        {
            'id': 3,
            'text': 'Java是一种面向对象的编程语言，由Sun公司开发。它具有跨平台的特性，"一次编写，到处运行"。',
            'metadata': {'source': 'wikipedia', 'timestamp': 1705277000}
        },
        {
            'id': 4,
            'text': 'C++是一种通用的编程语言，支持面向对象编程。它是C语言的扩展，增加了类和对象等特性。',
            'metadata': {'source': 'wikipedia', 'timestamp': 1705277100}
        },
        {
            'id': 5,
            'text': 'Python广泛应用于数据科学、机器学习、Web开发等领域。它有丰富的第三方库支持。',
            'metadata': {'source': 'blog', 'timestamp': 1705277200}
        },
        {
            'id': 6,
            'text': 'Python的语法简洁明了，代码可读性强。它支持多种编程范式，包括面向对象、函数式编程等。',
            'metadata': {'source': 'blog', 'timestamp': 1705277300}
        },
        {
            'id': 7,
            'text': 'JavaScript是Web开发的核心技术之一，与HTML和CSS一起构成了现代网页的基础。',
            'metadata': {'source': 'blog', 'timestamp': 1705277400}
        },
        {
            'id': 8,
            'text': 'Java在企业级应用开发中非常流行，许多大型系统都使用Java开发。',
            'metadata': {'source': 'blog', 'timestamp': 1705277500}
        }
    ]

def test_tfidf_reranker():
    print("\n=== 测试 TFIDFReranker ===")
    try:
        reranker = TFIDFReranker()
        documents = create_test_documents()
        query = "Python编程语言"
        
        results = reranker.rerank(query, documents, top_k=3)
        print(f"重排序完成，耗时: {reranker.last_rerank_time:.4f}秒")
        
        for i, doc in enumerate(results):
            print(f"{i+1}. [分数: {doc['rerank_score']:.4f}] {doc['text'][:50]}...")
    except Exception as e:
        print(f"测试失败: {e}")

def test_bm25_reranker():
    print("\n=== 测试 BM25Reranker ===")
    try:
        reranker = BM25Reranker()
        documents = create_test_documents()
        query = "Python编程语言"
        
        results = reranker.rerank(query, documents, top_k=3)
        print(f"重排序完成，耗时: {reranker.last_rerank_time:.4f}秒")
        
        for i, doc in enumerate(results):
            print(f"{i+1}. [分数: {doc['rerank_score']:.4f}] {doc['text'][:50]}...")
    except Exception as e:
        print(f"测试失败: {e}")

def test_semantic_reranker():
    print("\n=== 测试 SemanticReranker ===")
    try:
        reranker = SemanticReranker()
        documents = create_test_documents()
        query = "Python编程语言"
        
        results = reranker.rerank(query, documents, top_k=3)
        print(f"重排序完成，耗时: {reranker.last_rerank_time:.4f}秒")
        
        for i, doc in enumerate(results):
            print(f"{i+1}. [分数: {doc['rerank_score']:.4f}] {doc['text'][:50]}...")
    except Exception as e:
        print(f"测试失败: {e}")

def test_diversity_reranker():
    print("\n=== 测试 DiversityReranker ===")
    try:
        from reranker import BM25Reranker
        base_reranker = BM25Reranker()
        reranker = DiversityReranker(base_reranker=base_reranker, lambda_param=0.7)
        documents = create_test_documents()
        query = "Python编程语言"
        
        results = reranker.rerank(query, documents, top_k=3)
        print(f"重排序完成，耗时: {reranker.last_rerank_time:.4f}秒")
        
        for i, doc in enumerate(results):
            print(f"{i+1}. [分数: {doc['rerank_score']:.4f}] {doc['text'][:50]}...")
    except Exception as e:
        print(f"测试失败: {e}")

def test_mmr_reranker():
    print("\n=== 测试 MMRReranker ===")
    try:
        from reranker import BM25Reranker
        base_reranker = BM25Reranker()
        reranker = MMRReranker(base_reranker=base_reranker, lambda_param=0.7)
        documents = create_test_documents()
        query = "Python编程语言"
        
        results = reranker.rerank(query, documents, top_k=3)
        print(f"重排序完成，耗时: {reranker.last_rerank_time:.4f}秒")
        
        for i, doc in enumerate(results):
            print(f"{i+1}. [分数: {doc['rerank_score']:.4f}] {doc['text'][:50]}...")
    except Exception as e:
        print(f"测试失败: {e}")

def test_create_reranker():
    print("\n=== 测试 create_reranker 函数 ===")
    
    reranker_types = ['tf-idf', 'bm25', 'semantic', 'diversity', 'mmr']
    documents = create_test_documents()
    query = "Python编程语言"
    
    for reranker_type in reranker_types:
        try:
            reranker = create_reranker(reranker_type)
            results = reranker.rerank(query, documents, top_k=2)
            print(f"{reranker_type}: {len(results)} 个结果")
        except Exception as e:
            print(f"{reranker_type}: 失败 - {e}")

if __name__ == "__main__":
    print("开始测试所有重排序策略...")
    
    test_tfidf_reranker()
    test_bm25_reranker()
    test_semantic_reranker()
    test_diversity_reranker()
    test_mmr_reranker()
    test_create_reranker()
    
    print("\n测试完成！")
