from typing import List, Dict, Any, Optional, Union, AsyncGenerator, Generator
from .base import BaseLLM, ChatMessage
import asyncio


class AzureOpenAILLM(BaseLLM):
    """
    Azure OpenAI大语言模型
    
    支持通过Azure OpenAI服务使用GPT-4、GPT-3.5等模型。
    支持同步和异步调用。
    """
    
    def __init__(
        self,
        model: str = 'gpt-35-turbo',
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        api_version: Optional[str] = None,
        **kwargs: Any
    ) -> None:
        super().__init__(model, api_key, base_url, timeout, max_retries, **kwargs)
        try:
            from openai import AzureOpenAI, AsyncAzureOpenAI
            self.client = AzureOpenAI(
                api_key=api_key,
                azure_endpoint=base_url,
                api_version=api_version,
                timeout=timeout,
                max_retries=max_retries
            )
            self.async_client = AsyncAzureOpenAI(
                api_key=api_key,
                azure_endpoint=base_url,
                api_version=api_version,
                timeout=timeout,
                max_retries=max_retries
            )
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
    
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
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=normalized_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                stop=stop,
                **kwargs
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            raise RuntimeError(f"Azure OpenAI API error: {e}")
    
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
        normalized_messages = self._normalize_messages(messages)
        try:
            response = await self.async_client.chat.completions.create(
                model=self.model,
                messages=normalized_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                stop=stop,
                **kwargs
            )
            return response.choices[0].message.content or ""
        except Exception as e:
            raise RuntimeError(f"Azure OpenAI API error: {e}")
    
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
        normalized_messages = self._normalize_messages(messages)
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=normalized_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                stop=stop,
                stream=True,
                **kwargs
            )
            for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise RuntimeError(f"Azure OpenAI API streaming error: {e}")
    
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
        normalized_messages = self._normalize_messages(messages)
        try:
            stream = await self.async_client.chat.completions.create(
                model=self.model,
                messages=normalized_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                stop=stop,
                stream=True,
                **kwargs
            )
            async for chunk in stream:
                if chunk.choices[0].delta.content is not None:
                    yield chunk.choices[0].delta.content
        except Exception as e:
            raise RuntimeError(f"Azure OpenAI API streaming error: {e}")
    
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
            import tiktoken
            encoding = tiktoken.encoding_for_model(self.model)
            return len(encoding.encode(text))
        except ImportError:
            raise ImportError("Please install tiktoken: pip install tiktoken")
        except Exception:
            import tiktoken
            encoding = tiktoken.get_encoding("cl100k_base")
            return len(encoding.encode(text))
    
    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info.update({
            'provider': 'Azure OpenAI',
            'supports_function_calling': True
        })
        return info