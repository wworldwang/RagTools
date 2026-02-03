from typing import Dict, Any, List, Optional
from .base import BasePromptTemplate
from .basic import (
    SimpleRAGPrompt,
    CitedRAGPrompt,
    ConversationalRAGPrompt,
    HallucinationCheckerPrompt
)
from .advanced import (
    StructuredOutputPrompt,
    MultiLanguagePrompt,
    DomainSpecificPrompt,
    SummaryPrompt,
    CriticalThinkingPrompt,
    ToolUsePrompt
)


class PromptManager:
    """
    提示词管理器
    
    用于管理和获取各种提示词模板。
    """
    
    def __init__(self):
        """
        初始化提示词管理器
        """
        self.prompts: Dict[str, BasePromptTemplate] = {
            # 基础提示词模板
            'simple-rag': SimpleRAGPrompt(),
            'cited-rag': CitedRAGPrompt(),
            'conversational-rag': ConversationalRAGPrompt(),
            'hallucination-checker': HallucinationCheckerPrompt(),
            # 高级提示词模板
            'structured-output': StructuredOutputPrompt(),
            'multi-language': MultiLanguagePrompt(),
            'domain-specific': DomainSpecificPrompt(),
            'summary': SummaryPrompt(),
            'critical-thinking': CriticalThinkingPrompt(),
            'tool-use': ToolUsePrompt(),
        }
        
        # 提示词别名映射
        self.prompt_aliases: Dict[str, str] = {
            'basic': 'simple-rag',
            'default': 'simple-rag',
            'cite': 'cited-rag',
            'conversation': 'conversational-rag',
            'chat': 'conversational-rag',
            'hallucination': 'hallucination-checker',
            'accuracy': 'hallucination-checker',
            'structured': 'structured-output',
            'json': 'structured-output',
            'xml': 'structured-output',
            'multilingual': 'multi-language',
            'language': 'multi-language',
            'domain': 'domain-specific',
            'expert': 'domain-specific',
            'summarize': 'summary',
            'abstract': 'summary',
            'critical': 'critical-thinking',
            'analytical': 'critical-thinking',
            'tools': 'tool-use',
            'tool': 'tool-use',
        }
    
    def get_prompt(self, prompt_type: str) -> BasePromptTemplate:
        """
        获取提示词模板
        
        Args:
            prompt_type: 提示词类型
            
        Returns:
            提示词模板实例
            
        Raises:
            ValueError: 如果提示词类型不支持
        """
        # 检查别名
        if prompt_type in self.prompt_aliases:
            prompt_type = self.prompt_aliases[prompt_type]
        
        if prompt_type not in self.prompts:
            raise ValueError(
                f"Unsupported prompt type: {prompt_type}. "
                f"Supported types: {list(self.prompts.keys())}"
            )
        
        return self.prompts[prompt_type]
    
    def add_prompt(self, prompt_type: str, prompt_template: BasePromptTemplate) -> None:
        """
        添加提示词模板
        
        Args:
            prompt_type: 提示词类型
            prompt_template: 提示词模板实例
        """
        if not isinstance(prompt_template, BasePromptTemplate):
            raise TypeError("prompt_template must be an instance of BasePromptTemplate")
        
        self.prompts[prompt_type] = prompt_template
    
    def remove_prompt(self, prompt_type: str) -> None:
        """
        移除提示词模板
        
        Args:
            prompt_type: 提示词类型
        """
        if prompt_type in self.prompts:
            del self.prompts[prompt_type]
    
    def list_prompts(self) -> List[str]:
        """
        列出所有可用的提示词类型
        
        Returns:
            提示词类型列表
        """
        return list(self.prompts.keys())
    
    def list_aliases(self) -> Dict[str, str]:
        """
        列出所有提示词别名
        
        Returns:
            别名映射字典
        """
        return self.prompt_aliases.copy()
    
    def add_alias(self, alias: str, prompt_type: str) -> None:
        """
        添加提示词别名
        
        Args:
            alias: 别名
            prompt_type: 对应的提示词类型
        """
        if prompt_type not in self.prompts:
            raise ValueError(f"Prompt type {prompt_type} does not exist")
        
        self.prompt_aliases[alias] = prompt_type
    
    def format_prompt(self, prompt_type: str, query: str, documents: List[Dict[str, Any]], **kwargs) -> str:
        """
        格式化提示词
        
        Args:
            prompt_type: 提示词类型
            query: 查询文本
            documents: 检索到的文档列表
            **kwargs: 其他参数
            
        Returns:
            格式化后的提示词
        """
        prompt = self.get_prompt(prompt_type)
        return prompt.format(query, documents, **kwargs)
    
    def get_prompt_info(self, prompt_type: str) -> Dict[str, Any]:
        """
        获取提示词模板信息
        
        Args:
            prompt_type: 提示词类型
            
        Returns:
            提示词模板信息
        """
        prompt = self.get_prompt(prompt_type)
        return {
            'name': prompt.get_name(),
            'description': prompt.get_description(),
            'type': prompt_type
        }
    
    def create_custom_prompt(self, name: str, prompt_template: BasePromptTemplate) -> None:
        """
        创建自定义提示词模板
        
        Args:
            name: 提示词名称
            prompt_template: 提示词模板实例
        """
        self.add_prompt(name, prompt_template)


# 全局PromptManager实例
prompt_manager = PromptManager()


def get_prompt_template(prompt_type: str) -> BasePromptTemplate:
    """
    获取提示词模板
    
    Args:
        prompt_type: 提示词类型
        
    Returns:
        提示词模板实例
    """
    return prompt_manager.get_prompt(prompt_type)


def format_prompt(prompt_type: str, query: str, documents: List[Dict[str, Any]], **kwargs) -> str:
    """
    格式化提示词
    
    Args:
        prompt_type: 提示词类型
        query: 查询文本
        documents: 检索到的文档列表
        **kwargs: 其他参数
        
    Returns:
        格式化后的提示词
    """
    return prompt_manager.format_prompt(prompt_type, query, documents, **kwargs)


def list_prompts() -> List[str]:
    """
    列出所有可用的提示词类型
    
    Returns:
        提示词类型列表
    """
    return prompt_manager.list_prompts()


def list_prompt_aliases() -> Dict[str, str]:
    """
    列出所有提示词别名
    
    Returns:
        别名映射字典
    """
    return prompt_manager.list_aliases()


def get_prompt_info(prompt_type: str) -> Dict[str, Any]:
    """
    获取提示词模板信息
    
    Args:
        prompt_type: 提示词类型
        
    Returns:
        提示词模板信息
    """
    return prompt_manager.get_prompt_info(prompt_type)


def create_custom_prompt(name: str, prompt_template: BasePromptTemplate) -> None:
    """
    创建自定义提示词模板
    
    Args:
        name: 提示词名称
        prompt_template: 提示词模板实例
    """
    prompt_manager.create_custom_prompt(name, prompt_template)
