from typing import List, Dict, Any
from .base import BaseLLM

class LlamaCppLLM(BaseLLM):
    """
    Llama.cpp本地模型
    
    使用llama-cpp-python运行本地GGUF格式模型。
    """
    
    def __init__(self, model_path: str = None, n_ctx: int = 2048, **kwargs):
        """
        初始化Llama.cpp LLM
        
        Args:
            model_path: GGUF模型文件路径
            n_ctx: 上下文窗口大小
            **kwargs: 其他参数
        """
        super().__init__(model_path, None, **kwargs)
        if not model_path:
            raise ValueError("Please provide a model path for LlamaCppLLM")
        self.n_ctx = n_ctx
        
        try:
            from llama_cpp import Llama
            self.llm = Llama(model_path=model_path, n_ctx=n_ctx, **kwargs)
        except ImportError:
            raise ImportError("Please install llama-cpp-python: pip install llama-cpp-python")
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Returns:
            模型响应文本
        """
        # 构建提示
        prompt = self._build_prompt(messages)
        
        # 生成响应
        output = self.llm(prompt, max_tokens=1024, **kwargs)
        return output['choices'][0]['text'].strip()
    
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
                prompt += f"<|system|>\n{msg['content']}\n"
            elif msg['role'] == 'user':
                prompt += f"<|user|>\n{msg['content']}\n"
            elif msg['role'] == 'assistant':
                prompt += f"<|assistant|>\n{msg['content']}\n"
        
        prompt += "<|assistant|>\n"
        return prompt