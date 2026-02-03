from typing import List, Dict, Any
from .base import BaseLLM

class HuggingFaceLLM(BaseLLM):
    """
    HuggingFace大语言模型
    
    支持从HuggingFace加载各种开源模型，如Mistral、Llama、Qwen等。
    """
    
    def __init__(self, model_name: str = 'mistralai/Mistral-7B-Instruct-v0.1', 
                 device: str = None, quantization: str = None, **kwargs):
        """
        初始化HuggingFace LLM
        
        Args:
            model_name: HuggingFace模型名称
            device: 运行设备，如'cuda'、'cpu'等
            quantization: 量化方式，如'4bit'、'8bit'等
            **kwargs: 其他参数
        """
        super().__init__(model_name, None, **kwargs)
        self.device = device
        self.quantization = quantization
        
        try:
            from transformers import AutoTokenizer, AutoModelForCausalLM
            import torch
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            
            # 根据量化方式加载模型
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
                bnb_config = BitsAndBytesConfig(
                    load_in_8bit=True,
                )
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
            self.torch = torch
        except ImportError:
            raise ImportError("Please install transformers and torch: pip install transformers torch")
    
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """
        聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数，如max_new_tokens, temperature等
            
        Returns:
            模型响应文本
        """
        # 构建对话历史
        prompt = self._build_prompt(messages)
        
        # 生成响应
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        # 设置默认参数
        if 'max_new_tokens' not in kwargs:
            kwargs['max_new_tokens'] = 1024
        if 'do_sample' not in kwargs:
            kwargs['do_sample'] = True
        if 'temperature' not in kwargs:
            kwargs['temperature'] = 0.7
        
        with self.torch.no_grad():
            outputs = self.model.generate(**inputs, **kwargs)
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # 提取助手的响应
        return response[len(prompt):].strip()
    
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
    
    def stream_chat(self, messages: List[Dict[str, str]], **kwargs):
        """
        流式聊天模式
        
        Args:
            messages: 消息列表
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        from transformers import TextIteratorStreamer
        
        # 构建对话历史
        prompt = self._build_prompt(messages)
        
        # 设置默认参数
        if 'max_new_tokens' not in kwargs:
            kwargs['max_new_tokens'] = 1024
        if 'do_sample' not in kwargs:
            kwargs['do_sample'] = True
        if 'temperature' not in kwargs:
            kwargs['temperature'] = 0.7
        
        # 创建流式生成器
        streamer = TextIteratorStreamer(self.tokenizer, skip_prompt=True)
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        
        generation_kwargs = {
            **inputs,
            **kwargs,
            'streamer': streamer
        }
        
        # 生成
        thread = self.torch.Thread(target=self.model.generate, kwargs=generation_kwargs)
        thread.start()
        
        for text in streamer:
            yield text
        
        thread.join()
    
    def stream_generate(self, prompt: str, **kwargs):
        """
        流式生成模式
        
        Args:
            prompt: 提示文本
            **kwargs: 其他参数
            
        Returns:
            生成器，产生响应片段
        """
        messages = [{'role': 'user', 'content': prompt}]
        return self.stream_chat(messages, **kwargs)
    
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
                prompt += f"<|system|>\n{msg['content']}\n<|end|>\n"
            elif msg['role'] == 'user':
                prompt += f"<|user|>\n{msg['content']}\n<|end|>\n"
            elif msg['role'] == 'assistant':
                prompt += f"<|assistant|>\n{msg['content']}\n<|end|>\n"
        
        prompt += "<|assistant|>\n"
        return prompt
    
    def count_tokens(self, text: str) -> int:
        """
        计算文本的token数量
        
        Args:
            text: 输入文本
            
        Returns:
            token数量
        """
        tokens = self.tokenizer.encode(text)
        return len(tokens)