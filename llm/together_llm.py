from typing import List, Dict, Any, Optional, Union, AsyncGenerator, Generator
from .base import BaseLLM, ChatMessage
import asyncio


class TogetherLLM(BaseLLM):
    """
    Together AI大语言模型
    
    支持Together AI平台上的各种开源模型，如Llama、Mixtral等。
    支持同步和异步调用。
    """
    
    def __init__(
        self,
        model: str = 'mistralai/Mixtral-8x7B-Instruct-v0.1',
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        **kwargs: Any
    ) -> None:
        super().__init__(model, api_key, base_url, timeout, max_retries, **kwargs)
        try:
            import together
            self._together = together
            if api_key:
                self.client = together.Together(api_key=api_key)
                self.async_client = together.AsyncTogether(api_key=api_key)
            else:
                self.client = together.Together()
                self.async_client = together.AsyncTogether()
        except ImportError:
            raise ImportError("Please install together: pip install together")
    
    def _build_prompt(self, messages: List[Dict[str, str]]) -> str:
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
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{'role': 'user', 'content': prompt}],
                temperature=temperature,
                max_tokens=max_tokens or 1024,
                top_p=top_p,
                stop=stop,
                **kwargs
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            raise RuntimeError(f"Together AI API error: {e}")
    
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        try:
            response = self.client.completions.create(
                model=self.model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens or 1024,
                top_p=top_p,
                stop=stop,
                **kwargs
            )
            return response.choices[0].text or ""
        except Exception as e:
            raise RuntimeError(f"Together AI API error: {e}")
    
    async def achat(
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
        
        try:
            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=[{'role': 'user', 'content': prompt}],
                temperature=temperature,
                max_tokens=max_tokens or 1024,
                top_p=top_p,
                stop=stop,
                **kwargs
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            raise RuntimeError(f"Together AI API error: {e}")
    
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
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{'role': 'user', 'content': prompt}],
                temperature=temperature,
                max_tokens=max_tokens or 1024,
                top_p=top_p,
                stop=stop,
                stream=True,
                **kwargs
            )
            for chunk in response:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise RuntimeError(f"Together AI API streaming error: {e}")
    
    def stream_generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> Generator[str, None, None]:
        try:
            response = self.client.completions.create(
                model=self.model,
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens or 1024,
                top_p=top_p,
                stop=stop,
                stream=True,
                **kwargs
            )
            for chunk in response:
                if chunk.choices[0].text is not None:
                    yield chunk.choices[0].text
        except Exception as e:
            raise RuntimeError(f"Together AI API streaming error: {e}")
    
    async def astream_chat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        normalized_messages = self._normalize_messages(messages)
        prompt = self._build_prompt(normalized_messages)
        
        try:
            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=[{'role': 'user', 'content': prompt}],
                temperature=temperature,
                max_tokens=max_tokens or 1024,
                top_p=top_p,
                stop=stop,
                stream=True,
                **kwargs
            )
            async for chunk in response:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise RuntimeError(f"Together AI API streaming error: {e}")
    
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
        return len(text.split())
    
    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info.update({
            'provider': 'Together AI'
        })
        return info