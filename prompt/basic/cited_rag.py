from typing import List, Dict, Any
from ..base import BasePromptTemplate


class CitedRAGPrompt(BasePromptTemplate):
    """
    引用RAG提示词模板
    
    包含文档引用标记的提示词，适合需要引用来源的场景。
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
        context = "\n".join([f"[文档 {i+1}]\n{doc.get('text', '')}" for i, doc in enumerate(documents)])
        return f"上下文:\n{context}\n\n问题: {query}\n\n请根据上下文回答问题，并使用[1], [2]等标记引用文档来源。"
