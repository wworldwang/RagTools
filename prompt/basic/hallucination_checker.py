from typing import List, Dict, Any
from ..base import BasePromptTemplate


class HallucinationCheckerPrompt(BasePromptTemplate):
    """
    幻觉检查提示词模板
    
    防止生成幻觉的提示词，适合对准确性要求高的场景。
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
        return f"上下文:\n{context}\n\n问题: {query}\n\n请根据上下文回答问题，并确保回答中不包含上下文之外的信息。"
