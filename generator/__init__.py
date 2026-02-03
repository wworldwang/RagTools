"""
生成器模块

该模块实现多种RAG生成策略，用于基于检索到的文档生成回答。

主要功能：
1. 基本RAG：基于检索到的文档生成回答
2. 引用RAG：在回答中包含文档引用标记
3. 会话RAG：考虑对话历史的RAG生成
4. 幻觉检查RAG：检查生成回答中的幻觉内容

使用示例：
    from generator import create_generator
    
    # 创建引用RAG生成器
    generator = create_generator('cited', llm=llm)
    
    # 生成回答
    result = generator.generate("查询文本", retrieved_docs)
    answer = result['answer']
"""

from .generators import (
    BaseGenerator,
    BasicRAGGenerator,
    CitedRAGGenerator,
    ConversationalRAGGenerator,
    HallucinationCheckerRAGGenerator,
    GeneratorFactory,
    create_generator
)

__all__ = [
    "BaseGenerator",
    "BasicRAGGenerator",
    "CitedRAGGenerator",
    "ConversationalRAGGenerator",
    "HallucinationCheckerRAGGenerator",
    "GeneratorFactory",
    "create_generator"
]
