from typing import List, Dict, Any
from ..base import BasePromptTemplate


class SummaryPrompt(BasePromptTemplate):
    """
    摘要提示词模板
    
    专注于生成文档摘要的提示词模板。
    """
    
    def __init__(self, summary_length: str = 'medium', **kwargs):
        """
        初始化摘要提示词模板
        
        Args:
            summary_length: 摘要长度，可选值：short, medium, long
            **kwargs: 其他参数
        """
        super().__init__(**kwargs)
        self.summary_length = summary_length
    
    def format(self, query: str, documents: List[Dict[str, Any]], **kwargs) -> str:
        """
        格式化提示词
        
        Args:
            query: 查询文本（可选，用于指导摘要方向）
            documents: 检索到的文档列表
            **kwargs: 其他参数
            
        Returns:
            格式化后的提示词
        """
        context = "\n".join([f"{i+1}. {doc.get('text', '')}" for i, doc in enumerate(documents)])
        summary_length = kwargs.get('summary_length', self.summary_length)
        
        length_instruction = {
            'short': '请生成简短的摘要，控制在3-5句话以内。',
            'medium': '请生成中等长度的摘要，控制在1-2段以内。',
            'long': '请生成详细的摘要，全面覆盖文档的主要内容。'
        }.get(summary_length, '请生成中等长度的摘要，控制在1-2段以内。')
        
        query_instruction = f'根据以下查询指导摘要方向：{query}\n\n' if query else ''
        
        return f"上下文:\n{context}\n\n{query_instruction}{length_instruction}\n\n请根据上下文生成摘要。"
