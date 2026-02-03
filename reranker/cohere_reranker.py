"""
Cohere重排序策略
"""

import time
from typing import List, Dict, Any
from .rerankers import BaseReranker

class CohereReranker(BaseReranker):
    """
    Cohere重排序策略，使用Cohere的Rerank API
    """
    def __init__(self, model: str = 'rerank-english-v2.0', api_key: str = None):
        """
        初始化Cohere重排序器
        
        Args:
            model: Cohere模型名称
            api_key: Cohere API密钥
        """
        self.model = model
        self.api_key = api_key
        
        try:
            import cohere
            self.client = cohere.Client(api_key)
        except ImportError:
            raise ImportError("Please install cohere: pip install cohere")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用Cohere API重排序文档
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        # 提取文档文本
        doc_texts = [doc['text'] for doc in documents]
        
        try:
            # 调用Cohere Rerank API
            response = self.client.rerank(
                model=self.model,
                query=query,
                documents=doc_texts,
                top_n=top_k
            )
            
            # 处理结果
            reranked_docs = []
            for result in response.results:
                original_doc = documents[result.index]
                original_doc['rerank_score'] = result.relevance_score
                reranked_docs.append(original_doc)
            
            end_time = time.time()
            self.last_rerank_time = end_time - start_time
            
            return reranked_docs
            
        except Exception as e:
            print(f"Cohere Rerank API error: {e}")
            # 如果API调用失败，返回原始文档
            return documents[:top_k]
