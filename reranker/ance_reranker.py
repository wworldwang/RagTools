from abc import ABC
from typing import List, Dict, Any
from .rerankers import BaseReranker
import time
import numpy as np

class ANCEReranker(BaseReranker, ABC):
    """
    ANCE重排序器
    
    使用Approximate Nearest Neighbor Negative Contrastive Estimation (ANCE) 模型进行重排序，
    这是一种端到端的稠密检索模型。
    """
    
    def __init__(self, model_name: str = 'castorini/ance-msmarco-distilbert-base-v1', device: str = None):
        """
        初始化ANCE重排序器
        
        Args:
            model_name: ANCE模型名称
            device: 运行设备，如'cuda'或'cpu'
        """
        super().__init__()
        try:
            from transformers import AutoTokenizer, AutoModel
            import torch
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(self.device)
            self.model.eval()
            self.torch = torch
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用ANCE重排序
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        # 计算查询嵌入
        query_embedding = self._get_embedding(query, is_query=True)
        
        # 计算文档嵌入
        doc_embeddings = []
        for doc in documents:
            doc_embedding = self._get_embedding(doc['text'], is_query=False)
            doc_embeddings.append(doc_embedding)
        
        # 计算相似度分数
        scores = []
        for doc_embedding in doc_embeddings:
            score = self._compute_similarity(query_embedding, doc_embedding)
            scores.append(score)
        
        # 为文档添加分数
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        # 排序并返回top_k
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]
    
    def _get_embedding(self, text: str, is_query: bool = False) -> np.ndarray:
        """
        获取文本的嵌入
        
        Args:
            text: 输入文本
            is_query: 是否为查询文本
            
        Returns:
            文本嵌入
        """
        # 编码输入
        encoded_input = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        ).to(self.device)
        
        # 推理
        with self.torch.no_grad():
            outputs = self.model(**encoded_input)
            # 获取CLS token的嵌入
            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()[0]
        
        # 归一化
        embedding = embedding / np.linalg.norm(embedding)
        return embedding
    
    def _compute_similarity(self, query_embedding: np.ndarray, doc_embedding: np.ndarray) -> float:
        """
        计算查询和文档之间的相似度
        
        Args:
            query_embedding: 查询嵌入
            doc_embedding: 文档嵌入
            
        Returns:
            相似度分数
        """
        return float(np.dot(query_embedding, doc_embedding))