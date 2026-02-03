from typing import List, Dict, Any
from .base import BaseLLM

class MistralLLM(BaseLLM):
    """
    Mistral大语言模型
    
    支持Mistral-7B、Mixtral等Mistral AI模型。
    """
    
    def __init__(self, model: str = 'mistral-medium', api_key: str = None, **kwargs):
        """
        初始化Mistral LLM
        
        Args:
            model: 模型名称，如'mistral-medium', 'mixtral-8x7b'等
            api_key: Mistral API密钥
            **kwargs: 其他参数
        """
        super().__init__(model, api_key, **kwargs)
        try:
            from mistralai.client import MistralClient
            if api_key:
                self.client = MistralClient(api_key=api_key)
            else:
                self.client = MistralClient()
        except ImportError:
            raise ImportError("Please install mistralai: pip install mistralai")
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数，如temperature, max_tokens等
            
        Returns:
            模型响应文本
        """
        try:
            response = self.client.chat.complete(
                model=self.model,
                messages=messages,
                **kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"Mistral API error: {e}")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        生成模式
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            模型响应文本
        """
        messages = [{'role': 'user', 'content': prompt}]
        return self.chat(messages, **kwargs)
    
    def stream_chat(self, messages: List[Dict[str, str]], **kwargs):
        """
        流式聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        try:
            response = self.client.chat.stream(
                model=self.model,
                messages=messages,
                **kwargs
            )
            for chunk in response:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise RuntimeError(f"Mistral API streaming error: {e}")
    
    def stream_generate(self, prompt: str, **kwargs):
        """
        流式生成模式
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        messages = [{'role': 'user', 'content': prompt}]
        return self.stream_chat(messages, **kwargs)
    
    def count_tokens(self, text: str) -> int:
        """
        计算文本的token数量
        
        Args:
            text: 输入文本
            
        Returns:
            token数量
        """
        try:
            from mistralai.client import MistralClient
            return self.client.tokens.count(text)
        except Exception:
            return len(text.split())