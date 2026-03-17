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
"""

from typing import Dict, Any, Optional
from .base import BaseLLM


def _get_llm_class(name: str):
    llm_modules = {
        'OpenAILLM': ('llm.openai_llm', 'OpenAILLM'),
        'AnthropicLLM': ('llm.anthropic_llm', 'AnthropicLLM'),
        'GoogleGeminiLLM': ('llm.google_llm', 'GoogleGeminiLLM'),
        'HuggingFaceLLM': ('llm.huggingface_llm', 'HuggingFaceLLM'),
        'LlamaCppLLM': ('llm.local_llm', 'LlamaCppLLM'),
        'AzureOpenAILLM': ('llm.azure_llm', 'AzureOpenAILLM'),
        'CohereLLM': ('llm.cohere_llm', 'CohereLLM'),
        'MistralLLM': ('llm.mistral_llm', 'MistralLLM'),
        'TogetherLLM': ('llm.together_llm', 'TogetherLLM'),
    }
    if name in llm_modules:
        import importlib
        module_name, class_name = llm_modules[name]
        module = importlib.import_module(module_name)
        return getattr(module, class_name)
    return None


class LLMFactory:
    _llm_registry = {
        'openai': 'OpenAILLM',
        'gpt': 'OpenAILLM',
        'anthropic': 'AnthropicLLM',
        'claude': 'AnthropicLLM',
        'google': 'GoogleGeminiLLM',
        'gemini': 'GoogleGeminiLLM',
        'huggingface': 'HuggingFaceLLM',
        'hf': 'HuggingFaceLLM',
        'transformers': 'HuggingFaceLLM',
        'llama': 'LlamaCppLLM',
        'llamacpp': 'LlamaCppLLM',
        'local': 'LlamaCppLLM',
        'azure': 'AzureOpenAILLM',
        'azure-openai': 'AzureOpenAILLM',
        'cohere': 'CohereLLM',
        'command': 'CohereLLM',
        'mistral': 'MistralLLM',
        'mixtral': 'MistralLLM',
        'together': 'TogetherLLM',
    }
    
    @classmethod
    def register_llm(cls, name: str, llm_class: type):
        if not issubclass(llm_class, BaseLLM):
            raise ValueError(f"{llm_class} must be a subclass of BaseLLM")
        cls._llm_registry[name.lower()] = llm_class
    
    @classmethod
    def get_llm(cls, llm_type: str, **kwargs) -> BaseLLM:
        llm_type = llm_type.lower()
        
        if llm_type not in cls._llm_registry:
            raise ValueError(
                f"Unsupported LLM type: {llm_type}. "
                f"Supported types: {list(cls._llm_registry.keys())}"
            )
        
        llm_class_or_name = cls._llm_registry[llm_type]
        
        if isinstance(llm_class_or_name, str):
            llm_class = _get_llm_class(llm_class_or_name)
        else:
            llm_class = llm_class_or_name
        
        return llm_class(**kwargs)
    
    @classmethod
    def list_available_llms(cls) -> list:
        return list(cls._llm_registry.keys())
    
    @classmethod
    def get_llm_info(cls, llm_type: str) -> Dict[str, Any]:
        llm_type = llm_type.lower()
        
        if llm_type not in cls._llm_registry:
            raise ValueError(f"Unsupported LLM type: {llm_type}")
        
        llm_class_or_name = cls._llm_registry[llm_type]
        
        if isinstance(llm_class_or_name, str):
            llm_class = _get_llm_class(llm_class_or_name)
        else:
            llm_class = llm_class_or_name
        
        try:
            temp_instance = llm_class()
            info = temp_instance.get_model_info()
            info['class'] = llm_class.__name__
            info['module'] = llm_class.__module__
            return info
        except Exception:
            return {
                'class': llm_class.__name__,
                'module': llm_class.__module__,
                'type': llm_type
            }


class LLMRegistry:
    _instances = {}
    
    @classmethod
    def get_instance(cls, llm_type: str, **kwargs) -> BaseLLM:
        key = f"{llm_type}_{hash(frozenset(kwargs.items()))}"
        
        if key not in cls._instances:
            cls._instances[key] = LLMFactory.get_llm(llm_type, **kwargs)
        
        return cls._instances[key]
    
    @classmethod
    def clear_instances(cls):
        cls._instances.clear()


def create_llm(llm_type: str, **kwargs) -> BaseLLM:
    return LLMFactory.get_llm(llm_type, **kwargs)


def get_llm_instance(llm_type: str, **kwargs) -> BaseLLM:
    return LLMRegistry.get_instance(llm_type, **kwargs)


def list_llms() -> list:
    return LLMFactory.list_available_llms()


def get_llm_info(llm_type: str) -> Dict[str, Any]:
    return LLMFactory.get_llm_info(llm_type)


def register_custom_llm(name: str, llm_class: type):
    LLMFactory.register_llm(name, llm_class)


__all__ = [
    "BaseLLM",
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
