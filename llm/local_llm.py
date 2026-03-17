from typing import List, Dict, Any, Optional, Union, AsyncGenerator, Generator
from .base import BaseLLM, ChatMessage
import asyncio


class LlamaCppLLM(BaseLLM):
    """
    Llama.cpp本地模型
    
    使用llama-cpp-python运行本地GGUF格式模型。
    支持同步和异步调用。
    """
    
    def __init__(
        self,
        model_path: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        n_ctx: int = 2048,
        **kwargs: Any
    ) -> None:
        super().__init__(model_path or "", api_key, base_url, timeout, max_retries, **kwargs)
        if not model_path:
            raise ValueError("Please provide a model path for LlamaCppLLM")
        self.n_ctx = n_ctx
        
        try:
            from llama_cpp import Llama
            self.llm = Llama(model_path=model_path, n_ctx=n_ctx, **kwargs)
        except ImportError:
            raise ImportError("Please install llama-cpp-python: pip install llama-cpp-python")
    
    def _build_prompt(self, messages: List[Dict[str, str]]) -> str:
        prompt = ""
        for msg in messages:
            if msg['role'] == 'system':
                prompt += f"<|system|>\n{msg['content']}\n"
            elif msg['role'] == 'user':
                prompt += f"<|user|>\n{msg['content']}\n"
            elif msg['role'] == 'assistant':
                prompt += f"<|assistant| >\n{msg['content']}\n"
        prompt += "<|assistant| >\n"
        return prompt
    
    def chat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        normalized_messages = self._normalize_messages(messages)
        prompt = self._build_prompt(normalized_messages)
        
        output = self.llm(
            prompt,
            max_tokens=max_tokens or 1024,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            **kwargs
        )
        return output['choices'][0]['text'].strip()
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        messages = [{'role': 'user', 'content': prompt}]
        return self.chat(messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p, stop=stop, **kwargs)
    
    async def achat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        return await asyncio.to_thread(
            self.chat,
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            **kwargs
        )
    
    async def agenerate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        return await asyncio.to_thread(
            self.generate,
            prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            top_p=top_p,
            stop=stop,
            **kwargs
        )
    
    def stream_chat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> Generator[str, None, None]:
        normalized_messages = self._normalize_messages(messages)
        prompt = self._build_prompt(normalized_messages)
        
        for output in self.llm(
            prompt,
            max_tokens=max_tokens or 1024,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            stream=True,
            **kwargs
        ):
            if output['choices'][0]['text']:
                yield output['choices'][0]['text']
    
    def stream_generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> Generator[str, None, None]:
        messages = [{'role': 'user', 'content': prompt}]
        return self.stream_chat(messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p, stop=stop, **kwargs)
    
    async def astream_chat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        for chunk in self.stream_chat(messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p, stop=stop, **kwargs):
            yield chunk
    
    async def astream_generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        for chunk in self.stream_generate(prompt, temperature=temperature, max_tokens=max_tokens, top_p=top_p, stop=stop, **kwargs):
            yield chunk
    
    def count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode()))
    
    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info.update({
            'provider': 'LlamaCpp',
            'model_path': self.model,
            'n_ctx': self.n_ctx
        })
        return info
