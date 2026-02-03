from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class BaseLLM(ABC):
    """
    大语言模型基础类
    
    所有LLM实现都应该继承这个基类，并提供统一的接口。
    """
    
    def __init__(self, model: str = None, api_key: str = None, **kwargs):
        """
        初始化LLM
        
        Args:
            model: 模型名称或路径
            api_key: API密钥
            **kwargs: 其他参数
        """
        self.model = model
        self.api_key = api_key
        self.kwargs = kwargs
    
    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        聊天模式
        
        Args:
            messages: 消息列表，格式为 [{'role': 'user', 'content': '...'}, ...]
            **kwargs: 其他参数
            
        Returns:
            模型响应文本
        """
        pass
    
    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """
        生成模式
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            模型响应文本
        """
        pass
    
    def stream_chat(self, messages: List[Dict[str, str]], **kwargs):
        """
        流式聊天模式（可选实现）
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        raise NotImplementedError("Streaming not implemented for this LLM")
    
    def stream_generate(self, prompt: str, **kwargs):
        """
        流式生成模式（可选实现）
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        raise NotImplementedError("Streaming not implemented for this LLM")
    
    def count_tokens(self, text: str) -> int:
        """
        计算文本的token数量（可选实现）
        
        Args:
            text: 输入文本
            
        Returns:
            token数量
        """
        raise NotImplementedError("Token counting not implemented for this LLM")
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            模型信息字典
        """
        return {
            'model': self.model,
            'type': self.__class__.__name__,
            'supports_streaming': hasattr(self, 'stream_chat') and callable(self.stream_chat),
            'supports_token_counting': hasattr(self, 'count_tokens') and callable(self.count_tokens)
        }