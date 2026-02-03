from abc import ABC, abstractmethod
from typing import List, Dict, Any
from llm import BaseLLM

class BaseGenerator(ABC):
    @abstractmethod
    def generate(self, query: str, documents: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        pass

class BasicRAGGenerator(BaseGenerator):
    def __init__(self, llm: BaseLLM, system_prompt: str = None):
        self.llm = llm
        self.system_prompt = system_prompt or "你是一个助手，根据提供的上下文回答问题。"
    
    def generate(self, query: str, documents: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        # 构建上下文
        context = "\n".join([f"{i+1}. {doc['text']}" for i, doc in enumerate(documents)])
        
        # 构建提示
        prompt = f"上下文:\n{context}\n\n问题: {query}\n\n请根据上下文回答问题，不要添加上下文之外的信息。"
        
        # 构建消息
        messages = [
            {'role': 'system', 'content': self.system_prompt},
            {'role': 'user', 'content': prompt}
        ]
        
        # 生成回答
        answer = self.llm.chat(messages, **kwargs)
        
        return {
            'answer': answer,
            'sources': [doc['id'] for doc in documents]
        }

class CitedRAGGenerator(BaseGenerator):
    def __init__(self, llm: BaseLLM, system_prompt: str = None):
        self.llm = llm
        self.system_prompt = system_prompt or "你是一个助手，根据提供的上下文回答问题，并在回答中标注引用的文档来源。"
    
    def generate(self, query: str, documents: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        # 构建上下文
        context = "\n".join([f"[文档 {i+1}]\n{doc['text']}" for i, doc in enumerate(documents)])
        
        # 构建提示
        prompt = f"上下文:\n{context}\n\n问题: {query}\n\n请根据上下文回答问题，并使用[1], [2]等标记引用文档来源。"
        
        # 构建消息
        messages = [
            {'role': 'system', 'content': self.system_prompt},
            {'role': 'user', 'content': prompt}
        ]
        
        # 生成回答
        answer = self.llm.chat(messages, **kwargs)
        
        # 提取引用
        citations = []
        import re
        for doc in documents:
            if doc['id'] in answer:
                citations.append(doc['id'])
        
        return {
            'answer': answer,
            'sources': [doc['id'] for doc in documents],
            'citations': citations
        }

class ConversationalRAGGenerator(BaseGenerator):
    def __init__(self, llm: BaseLLM, system_prompt: str = None):
        self.llm = llm
        self.system_prompt = system_prompt or "你是一个助手，根据提供的上下文和对话历史回答问题。"
        self.conversation_history = []
    
    def generate(self, query: str, documents: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        # 构建上下文
        context = "\n".join([f"{i+1}. {doc['text']}" for i, doc in enumerate(documents)])
        
        # 构建提示
        prompt = f"上下文:\n{context}\n\n对话历史:\n{self._format_history()}\n\n新问题: {query}\n\n请根据上下文和对话历史回答问题。"
        
        # 构建消息
        messages = [
            {'role': 'system', 'content': self.system_prompt},
            {'role': 'user', 'content': prompt}
        ]
        
        # 生成回答
        answer = self.llm.chat(messages, **kwargs)
        
        # 更新对话历史
        self.conversation_history.append({'role': 'user', 'content': query})
        self.conversation_history.append({'role': 'assistant', 'content': answer})
        
        # 限制对话历史长度
        if len(self.conversation_history) > 10:
            self.conversation_history = self.conversation_history[-10:]
        
        return {
            'answer': answer,
            'sources': [doc['id'] for doc in documents],
            'conversation_history': self.conversation_history
        }
    
    def _format_history(self) -> str:
        history = ""
        for msg in self.conversation_history:
            if msg['role'] == 'user':
                history += f"用户: {msg['content']}\n"
            elif msg['role'] == 'assistant':
                history += f"助手: {msg['content']}\n"
        return history

class HallucinationCheckerRAGGenerator(BaseGenerator):
    def __init__(self, llm: BaseLLM, system_prompt: str = None):
        self.llm = llm
        self.system_prompt = system_prompt or "你是一个助手，根据提供的上下文回答问题，并检查回答是否包含幻觉。"
    
    def generate(self, query: str, documents: List[Dict[str, Any]], **kwargs) -> Dict[str, Any]:
        # 第一步：生成初步回答
        basic_generator = BasicRAGGenerator(self.llm, self.system_prompt)
        initial_result = basic_generator.generate(query, documents, **kwargs)
        initial_answer = initial_result['answer']
        
        # 第二步：检查幻觉
        hallucination_check = self._check_hallucination(initial_answer, documents)
        
        return {
            'answer': initial_answer,
            'sources': [doc['id'] for doc in documents],
            'hallucination_check': hallucination_check
        }
    
    def _check_hallucination(self, answer: str, documents: List[Dict[str, Any]]) -> Dict[str, Any]:
        # 构建上下文
        context = "\n".join([f"{i+1}. {doc['text']}" for i, doc in enumerate(documents)])
        
        # 构建检查提示
        prompt = f"上下文:\n{context}\n\n回答:\n{answer}\n\n请检查回答是否包含上下文之外的信息（幻觉），并指出具体的幻觉内容。"
        
        # 构建消息
        messages = [
            {'role': 'system', 'content': "你是一个助手，负责检查回答是否包含幻觉。"},
            {'role': 'user', 'content': prompt}
        ]
        
        # 生成检查结果
        check_result = self.llm.chat(messages)
        
        # 简单判断是否有幻觉
        has_hallucination = "是" in check_result or "有" in check_result
        
        return {
            'has_hallucination': has_hallucination,
            'details': check_result
        }

class GeneratorFactory:
    @staticmethod
    def get_generator(generator_type: str, llm: BaseLLM, **kwargs) -> BaseGenerator:
        if generator_type == 'basic':
            return BasicRAGGenerator(llm, **kwargs)
        elif generator_type == 'cited':
            return CitedRAGGenerator(llm, **kwargs)
        elif generator_type == 'conversational':
            return ConversationalRAGGenerator(llm, **kwargs)
        elif generator_type == 'hallucination-check':
            return HallucinationCheckerRAGGenerator(llm, **kwargs)
        else:
            raise ValueError(f"Unsupported generator type: {generator_type}")

def create_generator(generator_type: str, llm: BaseLLM, **kwargs) -> BaseGenerator:
    return GeneratorFactory.get_generator(generator_type, llm, **kwargs)
