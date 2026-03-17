"""
Cohere重排序策略
"""

import time
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker


class CohereReranker(BaseReranker):
    def __init__(
        self,
        model: str = 'rerank-english-v2.0',
        api_key: Optional[str] = None
    ) -> None:
        self.model = model
        self.api_key = api_key
        
        try:
            import cohere
            self.client = cohere.Client(api_key)
        except ImportError:
            raise ImportError("Please install cohere: pip install cohere")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        doc_texts = [doc['text'] for doc in documents]
        
        try:
            response = self.client.rerank(
                model=self.model,
                query=query,
                documents=doc_texts,
                top_n=top_k
            )
            
            reranked_docs: List[Dict[str, Any]] = []
            for result in response.results:
                original_doc = documents[result.index]
                original_doc['rerank_score'] = result.relevance_score
                reranked_docs.append(original_doc)
            
            end_time = time.time()
            self.last_rerank_time = end_time - start_time
            
            return reranked_docs
            
        except Exception as e:
            print(f"Cohere Rerank API error: {e}")
            return documents[:top_k]
