from typing import List, Dict, Any
from .base import BaseLLM

class TogetherLLM(BaseLLM):
    """
    Together AI大语言模型
    
    支持Together AI平台上的各种开源模型，如Llama、Mixtral等。
    """
    
    def __init__(self, model: str = 'mistralai/Mixtral-8x7B-Instruct-v0.1', api_key: str = None, **kwargs):
        """
        初始化Together AI LLM
        
        Args:
            model: 模型名称
            api_key: Together AI API密钥
            **kwargs: 其他参数
        """
        super().__init__(model, api_key, **kwargs)
        try:
            import together
            if api_key:
                self.client = together.Together(api_key=api_key)
            else:
                self.client = together.Together()
        except ImportError:
            raise ImportError("Please install together: pip install together")
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数，如temperature, max_tokens等
            
        Returns:
            模型响应文本
        """
        import together
        
        # 构建对话历史
        prompt = self._build_prompt(messages)
        
        # 设置默认参数
        if 'max_tokens' not in kwargs:
            kwargs['max_tokens'] = 1024
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{'role': 'user', 'content': prompt}],
                **kwargs
            )
            return response.choices[0].message.content
        except Exception as e:
            raise RuntimeError(f"Together AI API error: {e}")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        生成模式
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            模型响应文本
        """
        import together
        
        # 设置默认参数
        if 'max_tokens' not in kwargs:
            kwargs['max_tokens'] = 1024
        
        try:
            response = self.client.completions.create(
                model=self.model,
                prompt=prompt,
                **kwargs
            )
            return response.choices[0].text
        except Exception as e:
            raise RuntimeError(f"Together AI API error: {e}")
    
    def stream_chat(self, messages: List[Dict[str, str]], **kwargs):
        """
        流式聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        import together
        
        # 构建对话历史
        prompt = self._build_prompt(messages)
        
        # 设置默认参数
        if 'max_tokens' not in kwargs:
            kwargs['max_tokens'] = 1024
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{'role': 'user', 'content': prompt}],
                stream=True,
                **kwargs
            )
            for chunk in response:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise RuntimeError(f"Together AI API streaming error: {e}")
    
    def stream_generate(self, prompt: str, **kwargs):
        """
        流式生成模式
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        import together
        
        # 设置默认参数
        if 'max_tokens' not in kwargs:
            kwargs['max_tokens'] = 1024
        
        try:
            response = self.client.completions.create(
                model=self.model,
                prompt=prompt,
                stream=True,
                **kwargs
            )
            for chunk in response:
                if chunk.choices[0].text is not None:
                    yield chunk.choices[0].text
        except Exception as e:
            raise RuntimeError(f"Together AI API streaming error: {e}")
    
    def _build_prompt(self, messages: List[Dict[str, str]]) -> str:
        """
        构建提示词
        
        Args:
            messages: 消息列表
            
        Returns:
            构建好的提示词
        """
        prompt = ""
        
        for msg in messages:
            if msg['role'] == 'system':
                prompt += f"System: {msg['content']}\n\n"
            elif msg['role'] == 'user':
                prompt += f"User: {msg['content']}\n\n"
            elif msg['role'] == 'assistant':
                prompt += f"Assistant: {msg['content']}\n\n"
        
        prompt += "Assistant: "
        return prompt