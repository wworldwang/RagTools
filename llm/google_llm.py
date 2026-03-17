from typing import List, Dict, Any, Optional, Union, AsyncGenerator, Generator
from .base import BaseLLM, ChatMessage
import asyncio


class GoogleGeminiLLM(BaseLLM):
    """
    Google Gemini大语言模型
    
    支持Gemini-1.5、Gemini-1.0等Google模型。
    支持同步和异步调用。
    """
    
    def __init__(
        self,
        model: str = 'gemini-1.5-pro',
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        **kwargs: Any
    ) -> None:
        super().__init__(model, api_key, base_url, timeout, max_retries, **kwargs)
        try:
            import google.generativeai as genai
            self._genai = genai
            if api_key:
                genai.configure(api_key=api_key)
            self.client = genai.GenerativeModel(model)
        except ImportError:
            raise ImportError("Please install google-generativeai: pip install google-generativeai")
    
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
        
        chat = self.client.start_chat(history=[])
        
        generation_config: Dict[str, Any] = {
            'temperature': temperature,
            'top_p': top_p,
        }
        if max_tokens:
            generation_config['max_output_tokens'] = max_tokens
        if stop:
            generation_config['stop_sequences'] = [stop] if isinstance(stop, str) else stop
        
        generation_config.update(kwargs)
        
        response = None
        for msg in normalized_messages:
            if msg['role'] == 'user':
                try:
                    response = chat.send_message(msg['content'], generation_config=generation_config)
                except Exception as e:
                    raise RuntimeError(f"Google Gemini API error: {e}")
        
        return response.text if response else ""
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        generation_config: Dict[str, Any] = {
            'temperature': temperature,
            'top_p': top_p,
        }
        if max_tokens:
            generation_config['max_output_tokens'] = max_tokens
        if stop:
            generation_config['stop_sequences'] = [stop] if isinstance(stop, str) else stop
        
        generation_config.update(kwargs)
        
        try:
            response = self.client.generate_content(prompt, generation_config=generation_config)
            return response.text
        except Exception as e:
            raise RuntimeError(f"Google Gemini API error: {e}")
    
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
        
        chat = self.client.start_chat(history=[])
        
        generation_config: Dict[str, Any] = {
            'temperature': temperature,
            'top_p': top_p,
        }
        if max_tokens:
            generation_config['max_output_tokens'] = max_tokens
        if stop:
            generation_config['stop_sequences'] = [stop] if isinstance(stop, str) else stop
        
        generation_config.update(kwargs)
        
        for msg in normalized_messages:
            if msg['role'] == 'user':
                try:
                    response = chat.send_message(msg['content'], stream=True, generation_config=generation_config)
                    for chunk in response:
                        if chunk.text:
                            yield chunk.text
                except Exception as e:
                    raise RuntimeError(f"Google Gemini API streaming error: {e}")
    
    def stream_generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> Generator[str, None, None]:
        generation_config: Dict[str, Any] = {
            'temperature': temperature,
            'top_p': top_p,
        }
        if max_tokens:
            generation_config['max_output_tokens'] = max_tokens
        if stop:
            generation_config['stop_sequences'] = [stop] if isinstance(stop, str) else stop
        
        generation_config.update(kwargs)
        
        try:
            response = self.client.generate_content(prompt, stream=True, generation_config=generation_config)
            for chunk in response:
                if chunk.text:
                    yield chunk.text
        except Exception as e:
            raise RuntimeError(f"Google Gemini API streaming error: {e}")
    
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
        try:
            return self.client.count_tokens(text).total_tokens
        except Exception:
            return len(text.split())
    
    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info.update({
            'provider': 'Google',
            'supports_vision': True
        })
        return info
