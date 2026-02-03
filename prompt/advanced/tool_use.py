from typing import List, Dict, Any, Optional
from ..base import BasePromptTemplate


class ToolUsePrompt(BasePromptTemplate):
    """
    工具使用提示词模板
    
    指导模型使用外部工具的提示词模板。
    """
    
    def __init__(self, tools: Optional[List[Dict[str, Any]]] = None, **kwargs):
        """
        初始化工具使用提示词模板
        
        Args:
            tools: 可用工具列表
            **kwargs: 其他参数
        """
        super().__init__(**kwargs)
        self.tools = tools
    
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
        tools = kwargs.get('tools', self.tools)
        
        tools_str = ""
        if tools:
            import json
            tools_str = f"可用工具:\n{json.dumps(tools, indent=2)}\n\n"
        
        return f"上下文:\n{context}\n\n问题: {query}\n\n{tools_str}请分析问题，决定是否需要使用工具，并根据上下文和工具结果回答问题。"
