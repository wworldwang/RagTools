from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, AsyncGenerator, Generator, Union, Callable, TypeVar, Generic
from dataclasses import dataclass
from enum import Enum
import asyncio


class MessageRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    FUNCTION = "function"


@dataclass
class ChatMessage:
    role: MessageRole
    content: str
    name: Optional[str] = None
    
    def to_dict(self) -> Dict[str, str]:
        result: Dict[str, str] = {"role": self.role.value, "content": self.content}
        if self.name:
            result["name"] = self.name
        return result
    
    @classmethod
    def from_dict(cls, data: Dict[str, str]) -> "ChatMessage":
        return cls(
            role=MessageRole(data["role"]),
            content=data["content"],
            name=data.get("name")
        )


@dataclass
class LLMResponse:
    content: str
    model: str
    usage: Optional[Dict[str, int]] = None
    finish_reason: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class TokenUsage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


T = TypeVar('T')


class BaseLLM(ABC, Generic[T]):
    """
    大语言模型基础类
    
    所有LLM实现都应该继承这个基类，并提供统一的接口。
    支持同步和异步调用。
    """
    
    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        **kwargs: Any
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url
        self.timeout = timeout
        self.max_retries = max_retries
        self.kwargs = kwargs
        self._client: Optional[T] = None
    
    @abstractmethod
    def chat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        pass
    
    @abstractmethod
    def generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        pass
    
    @abstractmethod
    async def achat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        pass
    
    @abstractmethod
    async def agenerate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> str:
        pass
    
    def stream_chat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> Generator[str, None, None]:
        raise NotImplementedError("Streaming not implemented for this LLM")
    
    def stream_generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> Generator[str, None, None]:
        raise NotImplementedError("Streaming not implemented for this LLM")
    
    async def astream_chat(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        raise NotImplementedError("Async streaming not implemented for this LLM")
        yield ""
    
    async def astream_generate(
        self,
        prompt: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        stop: Optional[Union[str, List[str]]] = None,
        **kwargs: Any
    ) -> AsyncGenerator[str, None]:
        raise NotImplementedError("Async streaming not implemented for this LLM")
        yield ""
    
    def count_tokens(self, text: str) -> int:
        raise NotImplementedError("Token counting not implemented for this LLM")
    
    async def acount_tokens(self, text: str) -> int:
        return self.count_tokens(text)
    
    def get_model_info(self) -> Dict[str, Any]:
        return {
            'model': self.model,
            'type': self.__class__.__name__,
            'supports_streaming': hasattr(self, 'stream_chat') and callable(self.stream_chat),
            'supports_async': hasattr(self, 'achat') and callable(self.achat),
            'supports_token_counting': hasattr(self, 'count_tokens') and callable(self.count_tokens)
        }
    
    def _normalize_messages(
        self,
        messages: Union[List[Dict[str, str]], List[ChatMessage]]
    ) -> List[Dict[str, str]]:
        if messages and isinstance(messages[0], ChatMessage):
            return [msg.to_dict() for msg in messages]
        return messages
    
    def batch_generate(
        self,
        prompts: List[str],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any
    ) -> List[str]:
        results: List[str] = []
        for prompt in prompts:
            result = self.generate(prompt, temperature=temperature, max_tokens=max_tokens, **kwargs)
            results.append(result)
        return results
    
    async def abatch_generate(
        self,
        prompts: List[str],
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs: Any
    ) -> List[str]:
        tasks = [
            self.agenerate(prompt, temperature=temperature, max_tokens=max_tokens, **kwargs)
            for prompt in prompts
        ]
        return await asyncio.gather(*tasks)
    
    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(model={self.model})"
