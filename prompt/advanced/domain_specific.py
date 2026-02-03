from typing import List, Dict, Any
from ..base import BasePromptTemplate


class DomainSpecificPrompt(BasePromptTemplate):
    """
    领域特定提示词模板
    
    针对特定领域的提示词模板，如法律、医疗、技术等。
    """
    
    def __init__(self, domain: str = 'general', **kwargs):
        """
        初始化领域特定提示词模板
        
        Args:
            domain: 领域名称
            **kwargs: 其他参数
        """
        super().__init__(**kwargs)
        self.domain = domain
        self.domain_instructions = {
            'legal': '请以法律专业人士的身份回答，使用准确的法律术语，引用相关法律法规。',
            'medical': '请以医疗专业人士的身份回答，提供准确的医疗信息，避免给出具体的医疗建议。',
            'technical': '请以技术专家的身份回答，提供详细的技术解释和具体的解决方案。',
            'financial': '请以金融专业人士的身份回答，提供准确的金融信息和合理的建议。',
            'educational': '请以教育工作者的身份回答，提供清晰易懂的解释和有教育意义的内容。'
        }
    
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
        domain = kwargs.get('domain', self.domain)
        
        instruction = self.domain_instructions.get(domain, '')
        if not instruction and domain != 'general':
            instruction = f'请以{domain}领域专业人士的身份回答问题。'
        
        return f"上下文:\n{context}\n\n问题: {query}\n\n{instruction}\n\n请根据上下文回答问题。"
