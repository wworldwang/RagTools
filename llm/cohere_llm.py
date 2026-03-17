from typing import List, Dict, Any, Optional, Union, AsyncGenerator, Generator
from .base import BaseLLM, ChatMessage
import asyncio


class CohereLLM(BaseLLM):
    """
    Cohere大语言模型
    
    支持Command、Command Light等Cohere模型。
    支持同步和异步调用。
    """
    
    def __init__(
        self,
        model: str = 'command',
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        **kwargs: Any
    ) -> None:
        super().__init__(model, api_key, base_url, timeout, max_retries, **kwargs)
        try:
            import cohere
            self._cohere = cohere
            if api_key:
                self.client = cohere.Client(api_key)
                self.async_client = cohere.AsyncClient(api_key)
            else:
                self.client = cohere.Client()
                self.async_client = cohere.AsyncClient()
        except ImportError:
            raise ImportError("Please install cohere: pip install cohere")
    
    def _convert_messages(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]]
    ) -> tuple[Optional[str], List[Dict[str, str]], Optional[str]]:
        normalized_messages = self._normalize_messages(messages)
        chat_history: List[Dict[str, str]] = []
        system_message: Optional[str] = None
        last_user_message: Optional[str] = None
        
        for msg in normalized_messages:
            if msg['role'] == 'system':
                system_message = msg['content']
            elif msg['role'] == 'user':
                chat_history.append({'role': 'USER', 'message': msg['content']})
            elif msg['role'] == 'assistant':
                chat_history.append({'role': 'CHATBOT', 'message': msg['content']})
        
        if chat_history and chat_history[-1]['role'] == 'USER':
            last_user_message = chat_history[-1]['message']
            chat_history = chat_history[:-1]
        
        return system_message, chat_history, last_user_message
    
    def chat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        system_message, chat_history, last_user_message = self._convert_messages(messages)
        
        if not last_user_message:
            return ""
        
        api_kwargs: Dict[str, Any] = {
            'message': last_user_message,
            'chat_history': chat_history,
            'model': self.model,
            'max_tokens': max_tokens or 1024,
        }
        
        if system_message:
            api_kwargs['preamble'] = system_message
        
        api_kwargs.update(kwargs)
        
        try:
            response = self.client.chat(**api_kwargs)
            return response.text
        except Exception as e:
            raise RuntimeError(f"Cohere API error: {e}")
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        api_kwargs: Dict[str, Any] = {
            'prompt': prompt,
            'model': self.model,
            'max_tokens': max_tokens or 1024,
        }
        api_kwargs.update(kwargs)
        
        try:
            response = self.client.generate(**api_kwargs)
            return response.generations[0].text
        except Exception as e:
            raise RuntimeError(f"Cohere API error: {e}")
    
    async def achat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        system_message, chat_history, last_user_message = self._convert_messages(messages)
        
        if not last_user_message:
            return ""
        
        api_kwargs: Dict[str, Any] = {
            'message': last_user_message,
            'chat_history': chat_history,
            'model': self.model,
            'max_tokens': max_tokens or 1024,
        }
        
        if system_message:
            api_kwargs['preamble'] = system_message
        
        api_kwargs.update(kwargs)
        
        try:
            response = await self.async_client.chat(**api_kwargs)
            return response.text
        except Exception as e:
            raise RuntimeError(f"Cohere API error: {e}")
    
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
        system_message, chat_history, last_user_message = self._convert_messages(messages)
        
        if not last_user_message:
            return
        
        api_kwargs: Dict[str, Any] = {
            'message': last_user_message,
            'chat_history': chat_history,
            'model': self.model,
            'max_tokens': max_tokens or 1024,
        }
        
        if system_message:
            api_kwargs['preamble'] = system_message
        
        api_kwargs.update(kwargs)
        
        try:
            response = self.client.chat_stream(**api_kwargs)
            for event in response:
                if event.event_type == 'text-generation':
                    yield event.text
        except Exception as e:
            raise RuntimeError(f"Cohere API streaming error: {e}")
    
    def stream_generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> Generator[str, None, None]:
        api_kwargs: Dict[str, Any] = {
            'prompt': prompt,
            'model': self.model,
            'max_tokens': max_tokens or 1024,
        }
        api_kwargs.update(kwargs)
        
        try:
            response = self.client.generate_stream(**api_kwargs)
            for event in response:
                if event.event_type == 'text-generation':
                    yield event.text
        except Exception as e:
            raise RuntimeError(f"Cohere API streaming error: {e}")
    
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
            response = self.client.tokenize(text=text)
            return len(response.tokens)
        except Exception:
            return len(text.split())
    
    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info.update({
            'provider': 'Cohere'
        })
        return info