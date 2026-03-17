"""
LLM重排序策略
"""

import time
import re
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker


class LLMReranker(BaseReranker):
    def __init__(
        self,
        model_name: str = 'gpt-3.5-turbo',
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 100
    ) -> None:
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        try:
            import openai
            self.client = openai.OpenAI(api_key=api_key)
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        prompt = self._build_prompt(query, documents)
        
        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that ranks documents based on their relevance to a query."},
                    {"role": "user", "content": prompt}
                ],
                temperature=self.temperature,
                max_tokens=self.max_tokens
            )
            
            scores = self._parse_llm_response(response.choices[0].message.content, documents)
            
            for doc, score in zip(documents, scores):
                doc['rerank_score'] = score
            
            sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
            
            end_time = time.time()
            self.last_rerank_time = end_time - start_time
            
            return sorted_docs[:top_k]
            
        except Exception as e:
            print(f"LLM Rerank error: {e}")
            return documents[:top_k]
    
    def _build_prompt(self, query: str, documents: List[Dict[str, Any]]) -> str:
        prompt = f"Query: {query}\n\n"
        prompt += "Please rank the following documents based on their relevance to the query. "
        prompt += "Assign a relevance score from 0 to 1 for each document, where 1 is most relevant.\n\n"
        
        for i, doc in enumerate(documents):
            doc_text = doc['text'][:500]
            prompt += f"Document {i+1}: {doc_text}\n\n"
        
        prompt += "Provide the scores in the following format:\n"
        prompt += "Document 1: 0.95\n"
        prompt += "Document 2: 0.87\n"
        prompt += "...\n"
        
        return prompt
    
    def _parse_llm_response(
        self,
        response: Optional[str],
        documents: List[Dict[str, Any]]
    ) -> List[float]:
        scores: List[float] = []
        
        if response is None:
            return [0.5] * len(documents)
        
        pattern = r'Document\s*(\d+):\s*([\d.]+)'
        matches = re.findall(pattern, response, re.IGNORECASE)
        
        if matches:
            doc_scores: Dict[int, float] = {}
            for doc_num, score in matches:
                doc_scores[int(doc_num)] = float(score)
            
            for i in range(len(documents)):
                if i + 1 in doc_scores:
                    scores.append(doc_scores[i + 1])
                else:
                    scores.append(0.5)
        else:
            numbers = re.findall(r'[\d.]+', response)
            if len(numbers) >= len(documents):
                scores = [float(num) for num in numbers[:len(documents)]]
            else:
                scores = [0.5] * len(documents)
        
        return scores
