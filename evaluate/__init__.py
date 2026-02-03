"""
评估模块

该模块提供多种评估指标，用于评估RAG系统的性能。

主要功能：
1. 检索评估：计算MRR、nDCG、precision@k、recall@k等指标
2. 生成评估：计算BLEU、ROUGE、困惑度等指标
3. 幻觉评估：计算幻觉率
4. 整体评估：综合评估整个RAG系统的性能

使用示例：
    from evaluate import evaluate_rag
    
    # 评估RAG系统
    evaluation_result = evaluate_rag(
        queries=queries,
        ground_truths=ground_truths,
        retrieved_results=retrieved_results,
        generated_answers=generated_answers
    )
"""

from .evaluators import (
    BaseEvaluator,
    RetrievalEvaluator,
    GenerationEvaluator,
    HallucinationEvaluator,
    RAGEvaluator,
    evaluate_rag
)

__all__ = [
    "BaseEvaluator",
    "RetrievalEvaluator",
    "GenerationEvaluator",
    "HallucinationEvaluator",
    "RAGEvaluator",
    "evaluate_rag"
]
