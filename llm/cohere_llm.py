from typing import List, Dict, Any
from .base import BaseLLM

class CohereLLM(BaseLLM):
    """
    Cohere大语言模型
    
    支持Command、Command Light等Cohere模型。
    """
    
    def __init__(self, model: str = 'command', api_key: str = None, **kwargs):
        """
        初始化Cohere LLM
        
        Args:
            model: 模型名称，如'command', 'command-light'等
            api_key: Cohere API密钥
            **kwargs: 其他参数
        """
        super().__init__(model, api_key, **kwargs)
        try:
            import cohere
            if api_key:
                self.client = cohere.Client(api_key)
            else:
                self.client = cohere.Client()
        except ImportError:
            raise ImportError("Please install cohere: pip install cohere")
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数，如temperature, max_tokens等
            
        Returns:
            模型响应文本
        """
        import cohere
        
        # 构建对话历史
        chat_history = []
        system_message = None
        
        for msg in messages:
            if msg['role'] == 'system':
                system_message = msg['content']
            elif msg['role'] == 'user':
                chat_history.append({'role': 'USER', 'message': msg['content']})
            elif msg['role'] == 'assistant':
                chat_history.append({'role': 'CHATBOT', 'message': msg['content']})
        
        # 获取最后一条用户消息
        last_user_message = None
        if chat_history and chat_history[-1]['role'] == 'USER':
            last_user_message = chat_history[-1]['message']
            chat_history = chat_history[:-1]
        
        if not last_user_message:
            return ""
        
        # 设置默认参数
        if 'max_tokens' not in kwargs:
            kwargs['max_tokens'] = 1024
        
        # 如果有system message，添加到kwargs
        if system_message:
            kwargs['preamble'] = system_message
        
        try:
            response = self.client.chat(
                message=last_user_message,
                chat_history=chat_history,
                model=self.model,
                **kwargs
            )
            return response.text
        except Exception as e:
            raise RuntimeError(f"Cohere API error: {e}")
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        生成模式
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            模型响应文本
        """
        import cohere
        
        # 设置默认参数
        if 'max_tokens' not in kwargs:
            kwargs['max_tokens'] = 1024
        
        try:
            response = self.client.generate(
                prompt=prompt,
                model=self.model,
                **kwargs
            )
            return response.generations[0].text
        except Exception as e:
            raise RuntimeError(f"Cohere API error: {e}")
    
    def stream_chat(self, messages: List[Dict[str, str]], **kwargs):
        """
        流式聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        import cohere
        
        # 构建对话历史
        chat_history = []
        system_message = None
        
        for msg in messages:
            if msg['role'] == 'system':
                system_message = msg['content']
            elif msg['role'] == 'user':
                chat_history.append({'role': 'USER', 'message': msg['content']})
            elif msg['role'] == 'assistant':
                chat_history.append({'role': 'CHATBOT', 'message': msg['content']})
        
        # 获取最后一条用户消息
        last_user_message = None
        if chat_history and chat_history[-1]['role'] == 'USER':
            last_user_message = chat_history[-1]['message']
            chat_history = chat_history[:-1]
        
        if not last_user_message:
            return
        
        # 设置默认参数
        if 'max_tokens' not in kwargs:
            kwargs['max_tokens'] = 1024
        
        # 如果有system message，添加到kwargs
        if system_message:
            kwargs['preamble'] = system_message
        
        try:
            response = self.client.chat_stream(
                message=last_user_message,
                chat_history=chat_history,
                model=self.model,
                **kwargs
            )
            for event in response:
                if event.event_type == 'text-generation':
                    yield event.text
        except Exception as e:
            raise RuntimeError(f"Cohere API streaming error: {e}")
    
    def stream_generate(self, prompt: str, **kwargs):
        """
        流式生成模式
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        import cohere
        
        # 设置默认参数
        if 'max_tokens' not in kwargs:
            kwargs['max_tokens'] = 1024
        
        try:
            response = self.client.generate_stream(
                prompt=prompt,
                model=self.model,
                **kwargs
            )
            for event in response:
                if event.event_type == 'text-generation':
                    yield event.text
        except Exception as e:
            raise RuntimeError(f"Cohere API streaming error: {e}")