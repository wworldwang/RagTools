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
from .openai_llm import OpenAILLM
from .anthropic_llm import AnthropicLLM
from .google_llm import GoogleGeminiLLM
from .huggingface_llm import HuggingFaceLLM
from .local_llm import LlamaCppLLM
from .azure_llm import AzureOpenAILLM
from .cohere_llm import CohereLLM
from .mistral_llm import MistralLLM
from .together_llm import TogetherLLM


class LLMFactory:
    """
    大语言模型工厂类
    
    用于创建不同类型的LLM实例。
    """
    
    _llm_registry = {
        'openai': OpenAILLM,
        'gpt': OpenAILLM,
        'anthropic': AnthropicLLM,
        'claude': AnthropicLLM,
        'google': GoogleGeminiLLM,
        'gemini': GoogleGeminiLLM,
        'huggingface': HuggingFaceLLM,
        'hf': HuggingFaceLLM,
        'transformers': HuggingFaceLLM,
        'llama': LlamaCppLLM,
        'llamacpp': LlamaCppLLM,
        'local': LlamaCppLLM,
        'azure': AzureOpenAILLM,
        'azure-openai': AzureOpenAILLM,
        'cohere': CohereLLM,
        'command': CohereLLM,
        'mistral': MistralLLM,
        'mixtral': MistralLLM,
        'together': TogetherLLM,
    }
    
    @classmethod
    def register_llm(cls, name: str, llm_class: type):
        """
        注册新的LLM类型
        
        Args:
            name: LLM类型名称
            llm_class: LLM类
        """
        if not issubclass(llm_class, BaseLLM):
            raise ValueError(f"{llm_class} must be a subclass of BaseLLM")
        cls._llm_registry[name.lower()] = llm_class
    
    @classmethod
    def get_llm(cls, llm_type: str, **kwargs) -> BaseLLM:
        """
        创建LLM实例
        
        Args:
            llm_type: LLM类型
            **kwargs: LLM初始化参数
            
        Returns:
            LLM实例
        """
        llm_type = llm_type.lower()
        
        if llm_type not in cls._llm_registry:
            raise ValueError(
                f"Unsupported LLM type: {llm_type}. "
                f"Supported types: {list(cls._llm_registry.keys())}"
            )
        
        llm_class = cls._llm_registry[llm_type]
        return llm_class(**kwargs)
    
    @classmethod
    def list_available_llms(cls) -> list:
        """
        列出所有可用的LLM类型
        
        Returns:
            LLM类型列表
        """
        return list(cls._llm_registry.keys())
    
    @classmethod
    def get_llm_info(cls, llm_type: str) -> Dict[str, Any]:
        """
        获取LLM类型信息
        
        Args:
            llm_type: LLM类型
            
        Returns:
            LLM信息字典
        """
        llm_type = llm_type.lower()
        
        if llm_type not in cls._llm_registry:
            raise ValueError(f"Unsupported LLM type: {llm_type}")
        
        llm_class = cls._llm_registry[llm_type]
        
        # 创建一个临时实例来获取信息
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
    """
    LLM注册表
    
    用于管理和查询已注册的LLM类型。
    """
    
    _instances = {}
    
    @classmethod
    def get_instance(cls, llm_type: str, **kwargs) -> BaseLLM:
        """
        获取或创建LLM实例（单例模式）
        
        Args:
            llm_type: LLM类型
            **kwargs: LLM初始化参数
            
        Returns:
            LLM实例
        """
        key = f"{llm_type}_{hash(frozenset(kwargs.items()))}"
        
        if key not in cls._instances:
            cls._instances[key] = LLMFactory.get_llm(llm_type, **kwargs)
        
        return cls._instances[key]
    
    @classmethod
    def clear_instances(cls):
        """
        清除所有缓存的LLM实例
        """
        cls._instances.clear()


def create_llm(llm_type: str, **kwargs) -> BaseLLM:
    """
    创建LLM实例的便捷函数
    
    Args:
        llm_type: LLM类型
        **kwargs: LLM初始化参数
        
    Returns:
        LLM实例
        
    Examples:
        >>> llm = create_llm('openai', model='gpt-4', api_key='your-key')
        >>> response = llm.generate("Hello")
        
        >>> llm = create_llm('anthropic', model='claude-3-opus', api_key='your-key')
        >>> response = llm.chat([{'role': 'user', 'content': 'Hello'}])
        
        >>> llm = create_llm('local', model_path='/path/to/model.gguf')
        >>> response = llm.generate("Hello")
    """
    return LLMFactory.get_llm(llm_type, **kwargs)


def get_llm_instance(llm_type: str, **kwargs) -> BaseLLM:
    """
    获取或创建LLM实例（单例模式）
    
    Args:
        llm_type: LLM类型
        **kwargs: LLM初始化参数
        
    Returns:
        LLM实例
    """
    return LLMRegistry.get_instance(llm_type, **kwargs)


def list_llms() -> list:
    """
    列出所有可用的LLM类型
    
    Returns:
        LLM类型列表
    """
    return LLMFactory.list_available_llms()


def get_llm_info(llm_type: str) -> Dict[str, Any]:
    """
    获取LLM类型信息
    
    Args:
        llm_type: LLM类型
        
    Returns:
        LLM信息字典
    """
    return LLMFactory.get_llm_info(llm_type)


def register_custom_llm(name: str, llm_class: type):
    """
    注册自定义LLM类型
    
    Args:
        name: LLM类型名称
        llm_class: LLM类（必须继承自BaseLLM）
        
    Examples:
        >>> class MyCustomLLM(BaseLLM):
        ...     def chat(self, messages, **kwargs):
        ...         return "Custom response"
        ...     def generate(self, prompt, **kwargs):
        ...         return "Custom response"
        
        >>> register_custom_llm('myllm', MyCustomLLM)
        >>> llm = create_llm('myllm')
    """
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
