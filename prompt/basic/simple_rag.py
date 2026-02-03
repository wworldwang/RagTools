from typing import List, Dict, Any
from ..base import BasePromptTemplate


class SimpleRAGPrompt(BasePromptTemplate):
    """
    简单RAG提示词模板
    
    基础的上下文+问题格式，适用于大多数RAG场景。
    """
    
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
        context = "\n".join([f"{i+1}. {doc.get('text', '')}" for i, doc in enumerate(documents)])
        return f"上下文:\n{context}\n\n问题: {query}\n\n请根据上下文回答问题。"
