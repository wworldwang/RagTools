"""
嵌入模型模块

该模块提供多种文本嵌入模型的集成，用于将文本转换为向量表示。

主要功能：
1. SentenceTransformer嵌入：使用sentence-transformers库的预训练模型
2. OpenAI嵌入：使用OpenAI的文本嵌入API
3. HuggingFace嵌入：直接使用HuggingFace的预训练模型

使用示例：
    from embedding import create_embedder
    
    # 创建SentenceTransformer嵌入模型
    embedder = create_embedder('sentence-transformer', model_name='all-MiniLM-L6-v2')
    
    # 嵌入单个文本
    embedding = embedder.embed("这是一段文本")
    
    # 批量嵌入多个文本
    embeddings = embedder.embed_batch(["文本1", "文本2"])
"""

from .embedders import (
    BaseEmbedder,
    SentenceTransformerEmbedder,
    OpenAIEmbedder,
    HuggingFaceEmbedder,
    EmbedderFactory,
    create_embedder
)

__all__ = [
    "BaseEmbedder",
    "SentenceTransformerEmbedder",
    "OpenAIEmbedder",
    "HuggingFaceEmbedder",
    "EmbedderFactory",
    "create_embedder"
]
