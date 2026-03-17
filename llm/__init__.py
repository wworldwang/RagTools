"""
语言模型模块

该模块集成多种大语言模型提供商，用于生成RAG回答。

主要功能：
1. OpenAI：使用OpenAI的GPT模型
2. Anthropic：使用Anthropic的Claude模型
3. HuggingFace：使用HuggingFace的预训练模型
4. Google Gemini：使用Google的Gemini模型
5. Llama：使用本地部署的Llama模型
6. Azure OpenAI：使用Azure OpenAI服务
7. Cohere：使用Cohere的Command模型
8. Mistral：使用Mistral AI的模型
9. Together：使用Together AI平台模型

使用示例：
    from llm import create_llm
    
    # 创建OpenAI语言模型
    llm = create_llm('openai', model='gpt-3.5-turbo', api_key='your-api-key')
    
    # 生成回答
    response = llm.generate("问题文本")
    
    # 异步调用
    import asyncio
    response = asyncio.run(llm.agenerate("问题文本"))
"""

from .base import BaseLLM, ChatMessage, LLMResponse, TokenUsage, MessageRole
from .llms import (
    LLMFactory,
    LLMRegistry,
    create_llm,
    get_llm_instance,
    list_llms,
    get_llm_info,
    register_custom_llm
)

_lazy_imports = {
    'OpenAILLM': '.openai_llm',
    'AnthropicLLM': '.anthropic_llm',
    'GoogleGeminiLLM': '.google_llm',
    'HuggingFaceLLM': '.huggingface_llm',
    'LlamaCppLLM': '.local_llm',
    'AzureOpenAILLM': '.azure_llm',
    'CohereLLM': '.cohere_llm',
    'MistralLLM': '.mistral_llm',
    'TogetherLLM': '.together_llm',
}


def __getattr__(name):
    if name in _lazy_imports:
        import importlib
        module = importlib.import_module(_lazy_imports[name], package=__name__)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "BaseLLM",
    "ChatMessage",
    "LLMResponse",
    "TokenUsage",
    "MessageRole",
    "OpenAILLM",
    "AnthropicLLM",
    "GoogleGeminiLLM",
    "HuggingFaceLLM",
    "LlamaCppLLM",
    "AzureOpenAILLM",
    "CohereLLM",
    "MistralLLM",
    "TogetherLLM",
    "LLMFactory",
    "LLMRegistry",
    "create_llm",
    "get_llm_instance",
    "list_llms",
    "get_llm_info",
    "register_custom_llm"
]
