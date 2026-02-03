from abc import ABC, abstractmethod
from typing import Dict, Any, List, Optional


class BasePromptTemplate(ABC):
    """
    提示词模板基础类
    
    所有提示词模板都应该继承这个基类，并实现format方法。
    """
    
    def __init__(self, **kwargs):
        """
        初始化提示词模板
        
        Args:
            **kwargs: 模板配置参数
        """
        self.kwargs = kwargs
    
    @abstractmethod
    def format(self, query: str, documents: List[Dict[str, Any]], **kwargs) -> str:
        """
        格式化提示词
        
        Args:
            query: 查询文本
            documents: 检索到的文档列表
            **kwargs: 其他参数
            
        Returns:
            格式化后的提示词
        """
        pass
    
    def get_name(self) -> str:
        """
        获取模板名称
        
        Returns:
            模板名称
        """
        return self.__class__.__name__
    
    def get_description(self) -> str:
        """
        获取模板描述
        
        Returns:
            模板描述
        """
        return self.__doc__ or "No description"
