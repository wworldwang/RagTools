from typing import List, Dict, Any
from ..base import BasePromptTemplate


class CriticalThinkingPrompt(BasePromptTemplate):
    """
    批判性思维提示词模板
    
    指导模型进行批判性思考的提示词模板。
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
        
        return f"上下文:\n{context}\n\n问题: {query}\n\n请根据上下文回答问题，并：\n1. 分析问题的多个角度\n2. 评估不同观点的优缺点\n3. 提供基于证据的结论\n4. 指出可能的局限性"
