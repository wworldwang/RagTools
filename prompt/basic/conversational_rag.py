from typing import List, Dict, Any
from ..base import BasePromptTemplate


class ConversationalRAGPrompt(BasePromptTemplate):
    """
    会话RAG提示词模板
    
    考虑对话历史的提示词，适合多轮对话场景。
    """
    
    def format(self, query: str, documents: List[Dict[str, Any]], **kwargs) -> str:
        """
        格式化提示词
        
        Args:
            query: 查询文本
            documents: 检索到的文档列表
            **kwargs: 其他参数，包含conversation_history
            
        Returns:
            格式化后的提示词
        """
        context = "\n".join([f"{i+1}. {doc.get('text', '')}" for i, doc in enumerate(documents)])
        conversation_history = kwargs.get('conversation_history', [])
        
        history_str = ""
        for msg in conversation_history:
            if msg.get('role') == 'user':
                history_str += f"用户: {msg.get('content', '')}\n"
            elif msg.get('role') == 'assistant':
                history_str += f"助手: {msg.get('content', '')}\n"
        
        return f"上下文:\n{context}\n\n对话历史:\n{history_str}\n\n新问题: {query}\n\n请根据上下文和对话历史回答问题。"
