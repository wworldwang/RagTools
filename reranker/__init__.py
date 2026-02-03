"""
重排序策略包

该模块实现多种重排序策略，用于提高检索结果的质量。

主要功能：
1. CrossEncoderReranker：使用交叉编码器进行重排序
2. TFIDFReranker：基于TF-IDF的重排序
3. BM25Reranker：基于BM25的重排序
4. HybridReranker：混合重排序
5. CohereReranker：使用Cohere API进行重排序
6. LLMReranker：使用大语言模型进行重排序
7. ColBERTReranker：使用ColBERT模型进行重排序
8. DiversityReranker：考虑多样性的重排序
9. MMRReranker：使用最大边缘相关性的重排序
10. SemanticReranker：基于语义相似度的重排序
11. MultiCriteriaReranker：多标准重排序
12. DistilBERT_Reranker：使用DistilBERT模型进行重排序
13. ElectraReranker：使用Electra模型进行重排序
14. T5Reranker：使用T5模型进行重排序
15. Re2GReranker：基于图神经网络的重排序
16. ANCEReranker：使用ANCE模型进行重排序
17. SpladeReranker：基于稀疏向量的重排序
18. DeepCTReranker：基于上下文的术语权重学习
19. BERTWWMReranker：使用全词掩码BERT模型进行重排序
20. AdaRankReranker：基于梯度下降的排序融合
21. LambdaMART_Reranker：基于梯度提升决策树的排序

使用示例：
    from reranker import create_reranker
    
    # 创建交叉编码器重排序器
    reranker = create_reranker('cross-encoder')
    
    # 重排序检索结果
    reranked_results = reranker.rerank("查询文本", retrieved_documents, top_k=5)
"""

from .rerankers import (
    BaseReranker,
    CrossEncoderReranker,
    TFIDFReranker,
    BM25Reranker,
    HybridReranker,
    RerankerFactory,
    create_reranker
)
from .cohere_reranker import CohereReranker
from .llm_reranker import LLMReranker
from .colbert_reranker import ColBERTReranker
from .diversity_reranker import DiversityReranker
from .mmr_reranker import MMRReranker
from .semantic_reranker import SemanticReranker
from .multi_criteria_reranker import MultiCriteriaReranker, create_multi_criteria_reranker
from .distilbert_reranker import DistilBERT_Reranker
from .electra_reranker import ElectraReranker
from .t5_reranker import T5Reranker
from .re2g_reranker import Re2GReranker
from .ance_reranker import ANCEReranker
from .splade_reranker import SpladeReranker
from .deepct_reranker import DeepCTReranker
from .bert_wwm_reranker import BERTWWMReranker
from .adarank_reranker import AdaRankReranker
from .lambdamart_reranker import LambdaMART_Reranker

__all__ = [
    'BaseReranker',
    'CrossEncoderReranker',
    'TFIDFReranker',
    'BM25Reranker',
    'HybridReranker',
    'CohereReranker',
    'LLMReranker',
    'ColBERTReranker',
    'DiversityReranker',
    'MMRReranker',
    'SemanticReranker',
    'MultiCriteriaReranker',
    'DistilBERT_Reranker',
    'ElectraReranker',
    'T5Reranker',
    'Re2GReranker',
    'ANCEReranker',
    'SpladeReranker',
    'DeepCTReranker',
    'BERTWWMReranker',
    'AdaRankReranker',
    'LambdaMART_Reranker',
    'RerankerFactory',
    'create_reranker',
    'create_multi_criteria_reranker'
]
