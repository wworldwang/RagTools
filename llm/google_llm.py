from typing import List, Dict, Any
from .base import BaseLLM

class GoogleGeminiLLM(BaseLLM):
    """
    Google Gemini大语言模型
    
    支持Gemini-1.5、Gemini-1.0等Google模型。
    """
    
    def __init__(self, model: str = 'gemini-1.5-pro', api_key: str = None, **kwargs):
        """
        初始化Google Gemini LLM
        
        Args:
            model: 模型名称，如'gemini-1.5-pro', 'gemini-1.0-pro'等
            api_key: Google API密钥
            **kwargs: 其他参数
        """
        super().__init__(model, api_key, **kwargs)
        try:
            import google.generativeai as genai
            if api_key:
                genai.configure(api_key=api_key)
            self.model = genai.GenerativeModel(model)
        except ImportError:
            raise ImportError("Please install google-generativeai: pip install google-generativeai")
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数，如temperature, max_tokens等
            
        Returns:
            模型响应文本
        """
        import google.generativeai as genai
        
        # 构建对话历史
        chat = self.model.start_chat(history=[])
        
        # 发送所有消息
        response = None
        for msg in messages:
            if msg['role'] == 'user':
                try:
                    response = chat.send_message(msg['content'], **kwargs)
                except Exception as e:
                    raise RuntimeError(f"Google Gemini API error: {e}")
        
        return response.text if response else ""
    
    def generate(self, prompt: str, **kwargs) -> str:
        """
        生成模式
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            模型响应文本
        """
        import google.generativeai as genai
        try:
            response = self.model.generate_content(prompt, **kwargs)
            return response.text
        except Exception as e:
            raise RuntimeError(f"Google Gemini API error: {e}")
    
    def stream_chat(self, messages: List[Dict[str, str]], **kwargs):
        """
        流式聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        import google.generativeai as genai
        
        # 构建对话历史
        chat = self.model.start_chat(history=[])
        
        # 发送所有消息
        for msg in messages:
            if msg['role'] == 'user':
                try:
                    response = chat.send_message(msg['content'], stream=True, **kwargs)
                    for chunk in response:
                        if chunk.text:
                            yield chunk.text
                except Exception as e:
                    raise RuntimeError(f"Google Gemini API streaming error: {e}")
    
    def stream_generate(self, prompt: str, **kwargs):
        """
        流式生成模式
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        import google.generativeai as genai
        try:
            response = self.model.generate_content(prompt, stream=True, **kwargs)
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            raise RuntimeError(f"Google Gemini API streaming error: {e}")
    
    def count_tokens(self, text: str) -> int:
        """
        计算文本的token数量
        
        Args:
            text: 输入文本
            
        Returns:
            token数量
        """
        import google.generativeai as genai
        try:
            return self.model.count_tokens(text).total_tokens
        except Exception:
            return len(text.split())