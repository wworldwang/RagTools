from typing import List, Dict, Any
from .base import BaseLLM

class AnthropicLLM(BaseLLM):
    """
    Anthropic大语言模型
    
    支持Claude-3、Claude-2等Anthropic模型。
    """
    
    def __init__(self, model: str = 'claude-3-sonnet-20240229', api_key: str = None, **kwargs):
        """
        初始化Anthropic LLM
        
        Args:
            model: 模型名称，如'claude-3-sonnet', 'claude-3-opus'等
            api_key: Anthropic API密钥
            **kwargs: 其他参数
        """
        super().__init__(model, api_key, **kwargs)
        try:
            import anthropic
            if api_key:
                self.client = anthropic.Anthropic(api_key=api_key)
            else:
                self.client = anthropic.Anthropic()
        except ImportError:
            raise ImportError("Please install anthropic: pip install anthropic")
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数，如temperature, max_tokens等
            
        Returns:
            模型响应文本
        """
        import anthropic
        
        # 转换为Anthropic格式
        anthropic_messages = []
        system_prompt = None
        
        for msg in messages:
            if msg['role'] == 'system':
                system_prompt = msg['content']
            elif msg['role'] == 'user':
                anthropic_messages.append({'role': 'user', 'content': msg['content']})
            elif msg['role'] == 'assistant':
                anthropic_messages.append({'role': 'assistant', 'content': msg['content']})
        
        # 设置默认max_tokens
        if 'max_tokens' not in kwargs:
            kwargs['max_tokens'] = 1024
        
        # 如果有system prompt，添加到kwargs
        if system_prompt:
            kwargs['system'] = system_prompt
        
        try:
            response = self.client.messages.create(
                model=self.model,
                messages=anthropic_messages,
                **kwargs
            )
            return response.content[0].text
        except Exception as e:
            raise RuntimeError(f"Anthropic API error: {e}")
    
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
        import anthropic
        
        # 转换为Anthropic格式
        anthropic_messages = []
        system_prompt = None
        
        for msg in messages:
            if msg['role'] == 'system':
                system_prompt = msg['content']
            elif msg['role'] == 'user':
                anthropic_messages.append({'role': 'user', 'content': msg['content']})
            elif msg['role'] == 'assistant':
                anthropic_messages.append({'role': 'assistant', 'content': msg['content']})
        
        # 设置默认max_tokens
        if 'max_tokens' not in kwargs:
            kwargs['max_tokens'] = 1024
        
        # 如果有system prompt，添加到kwargs
        if system_prompt:
            kwargs['system'] = system_prompt
        
        try:
            with self.client.messages.stream(
                model=self.model,
                messages=anthropic_messages,
                **kwargs
            ) as stream:
                for text in stream.text_stream:
                    yield text
        except Exception as e:
            raise RuntimeError(f"Anthropic API streaming error: {e}")
    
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
        import anthropic
        try:
            return self.client.count_tokens(text)
        except Exception:
            import anthropic
            return len(anthropic.Client().count_tokens(text))