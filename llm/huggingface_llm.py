from typing import List, Dict, Any, Optional, Union, AsyncGenerator, Generator
from .base import BaseLLM, ChatMessage
import asyncio
import threading


class HuggingFaceLLM(BaseLLM):
    """
    HuggingFace大语言模型
    
    支持从HuggingFace加载各种开源模型，如Mistral、Llama、Qwen等。
    支持同步和异步调用。
    """
    
    def __init__(
        self,
        model_name: str = 'mistralai/Mistral-7B-Instruct-v0.1',
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: float = 60.0,
        max_retries: int = 3,
        device: Optional[str] = None,
        quantization: Optional[str] = None,
        **kwargs: Any
    ) -> None:
        super().__init__(model_name, api_key, base_url, timeout, max_retries, **kwargs)
        self.device = device
        self.quantization = quantization
        
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            
            self._torch = torch
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            if quantization == '4bit':
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    device_map="auto"
                )
            elif quantization == '8bit':
                from transformers import BitsAndBytesConfig
                bnb_config = BitsAndBytesConfig(load_in_8bit=True)
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    quantization_config=bnb_config,
                    device_map="auto"
                )
            else:
                self.model = AutoModelForCausalLM.from_pretrained(
                    model_name,
                    torch_dtype=torch.float16,
                    device_map="auto"
                )
            
            self.model.eval()
        except ImportError:
            raise ImportError("Please install transformers and torch: pip install transformers torch")
    
    def _build_prompt(self, messages: List[Dict[str, str]]) -> str:
        prompt = ""
        for msg in messages:
            if msg['role'] == 'system':
                prompt += f"<|system|>\n{msg['content']}\n<|end|>\n"
            elif msg['role'] == 'user':
                prompt += f"<|user|>\n{msg['content']}\n<|end|>\n"
            elif msg['role'] == 'assistant':
                prompt += f"<|assistant|>\n{msg['content']}\n<|end|>\n"
        prompt += "<|assistant|>\n"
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
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        generation_kwargs: Dict[str, Any] = {
            'max_new_tokens': max_tokens or 1024,
            'do_sample': True,
            'temperature': temperature,
        }
        
        if stop:
            generation_kwargs['stop_strings'] = [stop] if isinstance(stop, str) else stop
        
        generation_kwargs.update(kwargs)
        
        with self._torch.no_grad():
            outputs = self.model.generate(**inputs, **generation_kwargs)
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return response[len(prompt):].strip()
    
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
        from transformers import TextIteratorStreamer
        
        normalized_messages = self._normalize_messages(messages)
        prompt = self._build_prompt(normalized_messages)
        
        generation_kwargs: Dict[str, Any] = {
            'max_new_tokens': max_tokens or 1024,
            'do_sample': True,
            'temperature': temperature,
        }
        
        if stop:
            generation_kwargs['stop_strings'] = [stop] if isinstance(stop, str) else stop
        
        generation_kwargs.update(kwargs)
        
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        generation_kwargs = {**inputs, **generation_kwargs, 'streamer': streamer}
        
        thread = threading.Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        
        for text in streamer:
            yield text
        
        thread.join()
    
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
        tokens = self.tokenizer.encode(text)
        return len(tokens)
    
    def get_model_info(self) -> Dict[str, Any]:
        info = super().get_model_info()
        info.update({
            'provider': 'HuggingFace',
            'model_name': self.model,
            'device': self.device,
            'quantization': self.quantization
        })
        return info
