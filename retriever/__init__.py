"""
检索器模块

该模块实现多种检索策略，用于从向量存储中检索相关文档。

主要功能：
1. 向量检索：基于向量相似度的检索
2. 混合检索：结合向量检索和关键词检索
3. 多查询检索：生成多个查询变体以提高检索覆盖率
4. 上下文感知检索：利用对话上下文增强检索效果
5. BM25检索：基于BM25算法的关键词检索
6. BM25F检索：字段级BM25检索
7. TF-IDF检索：基于TF-IDF算法的关键词检索
8. 融合检索：结合多个检索器的结果
9. 重排序检索：先检索后重排序
10. 父文档检索：检索子文档后返回父文档
11. 层次化检索：支持多层级文档检索
12. 集成检索：使用多个检索器的集成结果
13. 时间衰减检索：根据文档时间进行衰减
14. 关键词检索：基于关键词匹配进行检索
15. 相似度检索：基于相似度计算进行检索
16. MMR检索：平衡相关性和多样性的检索
17. ColBERT检索：使用晚期交互机制的检索
18. DPR检索：使用密集 passage 检索
19. Cross-Encoder检索：使用交叉编码器进行重排序
20. Embedding Re-ranker检索：基于嵌入的重排序检索
21. 语义分块检索：基于语义分块的检索
22. 自适应检索：根据查询类型自动选择检索策略
23. 多样性感知检索：使用聚类确保检索结果多样性
24. 实体感知检索：基于实体信息增强检索结果

使用示例：
    from retriever import create_retriever
    
    # 创建向量检索器
    retriever = create_retriever('vector', embedder=embedder, vector_store=vector_store)
    
    # 检索相关文档
    results = retriever.retrieve("查询文本", top_k=5)
"""

from .retrievers import (
    BaseRetriever,
    VectorRetriever,
    HybridRetriever,
    MultiQueryRetriever,
    ContextAwareRetriever,
    RetrieverFactory,
    create_retriever
)

_lazy_imports = {
    'BM25Retriever': '.bm25_retriever',
    'BM25FRetriever': '.bm25f_retriever',
    'TFIDFRetriever': '.tfidf_retriever',
    'FusionRetriever': '.fusion_retriever',
    'RerankingRetriever': '.reranking_retriever',
    'ParentRetriever': '.parent_retriever',
    'HierarchicalRetriever': '.hierarchical_retriever',
    'EnsembleRetriever': '.ensemble_retriever',
    'TimeDecayRetriever': '.time_decay_retriever',
    'KeywordRetriever': '.keyword_retriever',
    'SimilarityRetriever': '.similarity_retriever',
    'MMRRetriever': '.mmr_retriever',
    'ColBERTRetriever': '.colbert_retriever',
    'DPRRetriever': '.dpr_retriever',
    'CrossEncoderRetriever': '.cross_encoder_retriever',
    'EmbeddingRerankerRetriever': '.embedding_reranker_retriever',
    'SemanticChunkRetriever': '.semantic_chunk_retriever',
    'AdaptiveRetriever': '.adaptive_retriever',
    'DiversityAwareRetriever': '.diversity_aware_retriever',
    'EntityAwareRetriever': '.entity_aware_retriever',
}


def __getattr__(name):
    if name in _lazy_imports:
        import importlib
        module = importlib.import_module(_lazy_imports[name], package=__name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaseRetriever",
    "VectorRetriever",
    "HybridRetriever",
    "MultiQueryRetriever",
    "ContextAwareRetriever",
    "RetrieverFactory",
    "create_retriever",
    "BM25Retriever",
    "BM25FRetriever",
    "TFIDFRetriever",
    "FusionRetriever",
    "RerankingRetriever",
    "ParentRetriever",
    "HierarchicalRetriever",
    "EnsembleRetriever",
    "TimeDecayRetriever",
    "KeywordRetriever",
    "SimilarityRetriever",
    "MMRRetriever",
    "ColBERTRetriever",
    "DPRRetriever",
    "CrossEncoderRetriever",
    "EmbeddingRerankerRetriever",
    "SemanticChunkRetriever",
    "AdaptiveRetriever",
    "DiversityAwareRetriever",
    "EntityAwareRetriever"
]
