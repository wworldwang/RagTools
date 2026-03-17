from typing import List, Dict, Any, Optional, Union, AsyncGenerator, Generator
from .base import BaseLLM, ChatMessage
import asyncio


class AnthropicLLM(BaseLLM):
    """
    Anthropic大语言模型
    
    支持Claude-3、Claude-2等Anthropic模型。
    支持同步和异步调用。
    """
    
    def __init__(
        self,
        model: str = 'claude-3-sonnet-20240229',
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        **kwargs: Any
    ) -> None:
        super().__init__(model, api_key, base_url, timeout, max_retries, **kwargs)
        try:
            import anthropic
            self._anthropic = anthropic
            self.client = anthropic.Anthropic(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries
            )
            self.async_client = anthropic.AsyncAnthropic(
                api_key=api_key,
                base_url=base_url,
                timeout=timeout,
                max_retries=max_retries
            )
        except ImportError:
            raise ImportError("Please install anthropic: pip install anthropic")
    
    def _convert_messages(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]]
    ) -> tuple[Optional[str], List[Dict[str, str]]]:
        normalized_messages = self._normalize_messages(messages)
        anthropic_messages: List[Dict[str, str]] = []
        system_prompt: Optional[str] = None
        
        for msg in normalized_messages:
            if msg['role'] == 'system':
                system_prompt = msg['content']
            elif msg['role'] == 'user':
                anthropic_messages.append({'role': 'user', 'content': msg['content']})
            elif msg['role'] == 'assistant':
                anthropic_messages.append({'role': 'assistant', 'content': msg['content']})
        
        return system_prompt, anthropic_messages
    
    def chat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        system_prompt, anthropic_messages = self._convert_messages(messages)
        
        if max_tokens is None:
            max_tokens = 1024
        
        api_kwargs: Dict[str, Any] = {
            'model': self.model,
            'messages': anthropic_messages,
            'max_tokens': max_tokens,
            'temperature': temperature,
            'top_p': top_p,
        }
        
        if system_prompt:
            api_kwargs['system'] = system_prompt
        if stop:
            api_kwargs['stop_sequences'] = [stop] if isinstance(stop, str) else stop
        
        api_kwargs.update(kwargs)
        
        try:
            response = self.client.messages.create(**api_kwargs)
            return response.content[0].text
        except Exception as e:
            raise RuntimeError(f"Anthropic API error: {e}")
    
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
        system_prompt, anthropic_messages = self._convert_messages(messages)
        
        if max_tokens is None:
            max_tokens = 1024
        
        api_kwargs: Dict[str, Any] = {
            'model': self.model,
            'messages': anthropic_messages,
            'max_tokens': max_tokens,
            'temperature': temperature,
            'top_p': top_p,
        }
        
        if system_prompt:
            api_kwargs['system'] = system_prompt
        if stop:
            api_kwargs['stop_sequences'] = [stop] if isinstance(stop, str) else stop
        
        api_kwargs.update(kwargs)
        
        try:
            response = await self.async_client.messages.create(**api_kwargs)
            return response.content[0].text
        except Exception as e:
            raise RuntimeError(f"Anthropic API error: {e}")
    
    async def agenerate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        messages = [{'role': 'user', 'content': prompt}]
        return await self.achat(messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p, stop=stop, **kwargs)
    
    def stream_chat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> Generator[str, None, None]:
        system_prompt, anthropic_messages = self._convert_messages(messages)
        
        if max_tokens is None:
            max_tokens = 1024
        
        api_kwargs: Dict[str, Any] = {
            'model': self.model,
            'messages': anthropic_messages,
            'max_tokens': max_tokens,
            'temperature': temperature,
            'top_p': top_p,
        }
        
        if system_prompt:
            api_kwargs['system'] = system_prompt
        if stop:
            api_kwargs['stop_sequences'] = [stop] if isinstance(stop, str) else stop
        
        api_kwargs.update(kwargs)
        
        try:
            with self.client.messages.stream(**api_kwargs) as stream:
                for text in stream.text_stream:
                    yield text
        except Exception as e:
            raise RuntimeError(f"Anthropic API streaming error: {e}")
    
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
        system_prompt, anthropic_messages = self._convert_messages(messages)
        
        if max_tokens is None:
            max_tokens = 1024
        
        api_kwargs: Dict[str, Any] = {
            'model': self.model,
            'messages': anthropic_messages,
            'max_tokens': max_tokens,
            'temperature': temperature,
            'top_p': top_p,
        }
        
        if system_prompt:
            api_kwargs['system'] = system_prompt
        if stop:
            api_kwargs['stop_sequences'] = [stop] if isinstance(stop, str) else stop
        
        api_kwargs.update(kwargs)
        
        try:
            async with self.async_client.messages.stream(**api_kwargs) as stream:
                async for text in stream.text_stream:
                    yield text
        except Exception as e:
            raise RuntimeError(f"Anthropic API streaming error: {e}")
    
    async def astream_generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        messages = [{'role': 'user', 'content': prompt}]
        async for chunk in self.astream_chat(messages, temperature=temperature, max_tokens=max_tokens, top_p=top_p, stop=stop, **kwargs):
            yield chunk
    
    def count_tokens(self, text: str) -> int:
        try:
            return self.client.count_tokens(text)
        except Exception:
            return len(text.split())
    
    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info.update({
            'provider': 'Anthropic',
            'supports_vision': 'vision' in str(self.model).lower() or 'claude-3' in str(self.model).lower()
        })
        return info
