from typing import List, Dict, Any
from .base import BaseLLM

class OpenAILLM(BaseLLM):
    """
    OpenAI大语言模型
    
    支持GPT-4、GPT-3.5等OpenAI模型。
    """
    
    def __init__(self, model: str = 'gpt-3.5-turbo', api_key: str = None, base_url: str = None, **kwargs):
        """
        初始化OpenAI LLM
        
        Args:
            model: 模型名称，如'gpt-4', 'gpt-3.5-turbo'等
            api_key: OpenAI API密钥
            base_url: 自定义API基础URL
            **kwargs: 其他参数
        """
        super().__init__(model, api_key, **kwargs)
        try:
            import openai
            if api_key:
                openai.api_key = api_key
            if base_url:
                openai.base_url = base_url
            self.client = openai.OpenAI(api_key=api_key, base_url=base_url)
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数，如temperature, max_tokens等
            
        Returns:
            模型响应文本
        """
        import openai
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                **kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"OpenAI API error: {e}")
    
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
        import openai
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
                **kwargs
            )
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise RuntimeError(f"OpenAI API streaming error: {e}")
    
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
            import tiktoken
            encoding = tiktoken.encoding_for_model(self.model)
            return len(encoding.encode(text))
        except ImportError:
            raise ImportError("Please install tiktoken: pip install tiktoken")
        except Exception:
            import tiktoken
            encoding = tiktoken.get_encoding("cl100k_base")
            return len(encoding.encode(text))