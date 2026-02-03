"""
文本分块模块

该模块提供多种文本分块策略，用于将长文本分割成适合嵌入和检索的小块。

主要功能：
1. 固定长度分块：按照指定长度分割文本，尝试在句子边界处分割
2. 句子级分块：基于句子边界分割文本，确保语义完整性
3. 段落级分块：基于段落边界分割文本，保持内容的逻辑结构
4. 递归分块：从段落到句子到单词的多层次递归分割

使用示例：
    from chunks import split_text
    
    text = "长文本内容..."
    chunks = split_text(text, splitter_type='recursive', chunk_size=1000, chunk_overlap=200)
"""

from .chunkers import (
    BaseSplitter,
    FixedLengthSplitter,
    SentenceSplitter,
    ParagraphSplitter,
    RecursiveSplitter,
    SplitterFactory,
    split_text
)

__all__ = [
    "BaseSplitter",
    "FixedLengthSplitter",
    "SentenceSplitter",
    "ParagraphSplitter",
    "RecursiveSplitter",
    "SplitterFactory",
    "split_text"
]

