from typing import List, Dict, Any
from ..base import BasePromptTemplate


class MultiLanguagePrompt(BasePromptTemplate):
    """
    多语言提示词模板
    
    支持指定回答语言的提示词模板。
    """
    
    def __init__(self, default_language: str = 'Chinese', **kwargs):
        """
        初始化多语言提示词模板
        
        Args:
            default_language: 默认回答语言
            **kwargs: 其他参数
        """
        super().__init__(**kwargs)
        self.default_language = default_language
    
    def format(self, query: str, documents: List[Dict[str, Any]], **kwargs) -> str:
        """
        格式化提示词
        
        Args:
            query: 查询文本
            documents: 检索到的文档列表
            **kwargs: 其他参数，包含language
            
        Returns:
            格式化后的提示词
        """
        context = "\n".join([f"{i+1}. {doc.get('text', '')}" for i, doc in enumerate(documents)])
        language = kwargs.get('language', self.default_language)
        
        return f"上下文:\n{context}\n\n问题: {query}\n\n请根据上下文用{language}回答问题。"
