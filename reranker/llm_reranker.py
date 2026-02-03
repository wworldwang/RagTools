"""
LLM重排序策略
"""

import time
import re
from typing import List, Dict, Any
from .rerankers import BaseReranker

class LLMReranker(BaseReranker):
    """
    LLM重排序策略，使用大语言模型进行重排序
    """
    def __init__(self, model_name: str = 'gpt-3.5-turbo', api_key: str = None, 
                 temperature: float = 0.0, max_tokens: int = 100):
        """
        初始化LLM重排序器
        
        Args:
            model_name: 模型名称
            api_key: API密钥
            temperature: 温度参数
            max_tokens: 最大token数
        """
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        try:
            import openai
            self.client = openai.OpenAI(api_key=api_key)
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用LLM重排序文档
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        # 构建提示词
        prompt = self._build_prompt(query, documents)
        
        try:
            # 调用LLM API
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that ranks documents based on their relevance to a query."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            # 解析LLM响应
            scores = self._parse_llm_response(response.choices[0].message.content, documents)
            
            # 为文档添加分数
            for doc, score in zip(documents, scores):
                doc['rerank_score'] = score
            
            # 排序并返回top_k
            sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
            
            end_time = time.time()
            self.last_rerank_time = end_time - start_time
            
            return sorted_docs[:top_k]
            
        except Exception as e:
            print(f"LLM Rerank error: {e}")
            # 如果LLM调用失败，返回原始文档
            return documents[:top_k]
    
    def _build_prompt(self, query: str, documents: List[Dict[str, Any]]) -> str:
        """
        构建LLM提示词
        
        Args:
            query: 查询文本
            documents: 文档列表
            
        Returns:
            提示词
        """
        prompt = f"Query: {query}\n\n"
        prompt += "Please rank the following documents based on their relevance to the query. "
        prompt += "Assign a relevance score from 0 to 1 for each document, where 1 is most relevant.\n\n"
        
        for i, doc in enumerate(documents):
            doc_text = doc['text'][:500]  # 限制文档长度
            prompt += f"Document {i+1}: {doc_text}\n\n"
        
        prompt += "Provide the scores in the following format:\n"
        prompt += "Document 1: 0.95\n"
        prompt += "Document 2: 0.87\n"
        prompt += "...\n"
        
        return prompt
    
    def _parse_llm_response(self, response: str, documents: List[Dict[str, Any]]) -> List[float]:
        """
        解析LLM响应，提取分数
        
        Args:
            response: LLM响应文本
            documents: 文档列表
            
        Returns:
            分数列表
        """
        scores = []
        
        # 尝试解析格式化的分数
        pattern = r'Document\s*(\d+):\s*([\d.]+)'
        matches = re.findall(pattern, response, re.IGNORECASE)
        
        if matches:
            # 根据文档顺序排序分数
            doc_scores = {}
            for doc_num, score in matches:
                doc_scores[int(doc_num)] = float(score)
            
            # 确保所有文档都有分数
            for i in range(len(documents)):
                if i + 1 in doc_scores:
                    scores.append(doc_scores[i + 1])
                else:
                    # 如果没有找到分数，使用默认值
                    scores.append(0.5)
        else:
            # 如果没有找到格式化的分数，尝试提取所有数字
            numbers = re.findall(r'[\d.]+', response)
            if len(numbers) >= len(documents):
                scores = [float(num) for num in numbers[:len(documents)]]
            else:
                # 如果没有找到足够的数字，使用默认分数
                scores = [0.5] * len(documents)
        
        return scores
