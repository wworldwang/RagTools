from typing import List, Dict, Any, Optional
from ..base import BasePromptTemplate


class StructuredOutputPrompt(BasePromptTemplate):
    """
    结构化输出提示词模板
    
    指导模型生成JSON、XML等结构化格式的输出。
    """
    
    def __init__(self, output_schema: Optional[Dict[str, Any]] = None, **kwargs):
        """
        初始化结构化输出提示词模板
        
        Args:
            output_schema: 输出结构定义
            **kwargs: 其他参数
        """
        super().__init__(**kwargs)
        self.output_schema = output_schema
    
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
        output_format = kwargs.get('output_format', 'json')
        schema = kwargs.get('output_schema', self.output_schema)
        
        schema_str = ""
        if schema:
            import json
            schema_str = f"输出结构定义:\n{json.dumps(schema, indent=2)}\n\n"
        
        return f"上下文:\n{context}\n\n问题: {query}\n\n{schema_str}请根据上下文回答问题，并以{output_format}格式输出结果。"
