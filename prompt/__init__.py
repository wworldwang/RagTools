"""
提示词模块

该模块管理和优化RAG系统中的提示词模板，用于指导语言模型生成高质量的回答。

主要功能：
1. 基础RAG提示词：简单的上下文+问题格式
2. 引用RAG提示词：包含文档引用标记的提示词
3. 会话RAG提示词：考虑对话历史的提示词
4. 幻觉检查提示词：防止生成幻觉的提示词
5. 结构化输出提示词：指导模型生成JSON等结构化格式
6. 多语言提示词：支持指定回答语言
7. 领域特定提示词：针对特定领域的专业回答
8. 摘要提示词：专注于生成文档摘要
9. 批判性思维提示词：指导模型进行批判性思考
10. 工具使用提示词：指导模型使用外部工具

使用示例：
    from prompt import format_prompt
    
    # 格式化提示词
    prompt = format_prompt('cited-rag', "查询文本", retrieved_docs)
    
    # 使用结构化输出提示词
    schema = {"answer": "str", "sources": ["str"]}
    prompt = format_prompt('structured-output', "查询文本", retrieved_docs, 
                          output_format="json", output_schema=schema)
    
    # 使用多语言提示词
    prompt = format_prompt('multi-language', "查询文本", retrieved_docs, 
                          language="English")
"""

from .base import BasePromptTemplate
from .basic import (
    SimpleRAGPrompt,
    CitedRAGPrompt,
    ConversationalRAGPrompt,
    HallucinationCheckerPrompt
)
from .advanced import (
    StructuredOutputPrompt,
    MultiLanguagePrompt,
    DomainSpecificPrompt,
    SummaryPrompt,
    CriticalThinkingPrompt,
    ToolUsePrompt
)
from .manager import (
    PromptManager,
    prompt_manager,
    get_prompt_template,
    format_prompt,
    list_prompts,
    list_prompt_aliases,
    get_prompt_info,
    create_custom_prompt
)

__all__ = [
    # 基础类
    "BasePromptTemplate",
    
    # 基础提示词模板
    "SimpleRAGPrompt",
    "CitedRAGPrompt",
    "ConversationalRAGPrompt",
    "HallucinationCheckerPrompt",
    
    # 高级提示词模板
    "StructuredOutputPrompt",
    "MultiLanguagePrompt",
    "DomainSpecificPrompt",
    "SummaryPrompt",
    "CriticalThinkingPrompt",
    "ToolUsePrompt",
    
    # 管理器和工具函数
    "PromptManager",
    "prompt_manager",
    "get_prompt_template",
    "format_prompt",
    "list_prompts",
    "list_prompt_aliases",
    "get_prompt_info",
    "create_custom_prompt"
]
