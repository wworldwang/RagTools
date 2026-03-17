from abc import ABC
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker
import time
import numpy as np


class ANCEReranker(BaseReranker, ABC):
    def __init__(
        self,
        model_name: str = 'castorini/ance-msmarco-distilbert-base-v1',
        device: Optional[str] = None
    ) -> None:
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
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        query_embedding = self._get_embedding(query, is_query=True)
        
        doc_embeddings: List[np.ndarray] = []
        for doc in documents:
            doc_embedding = self._get_embedding(doc['text'], is_query=False)
            doc_embeddings.append(doc_embedding)
        
        scores: List[float] = []
        for doc_embedding in doc_embeddings:
            score = self._compute_similarity(query_embedding, doc_embedding)
            scores.append(score)
        
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]
    
    def _get_embedding(
        self,
        text: str,
        is_query: bool = False
    ) -> np.ndarray:
        encoded_input = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        ).to(self.device)
        
        with self.torch.no_grad():
            outputs = self.model(**encoded_input)
            embedding = outputs.last_hidden_state[:, 0, :].cpu().numpy()[0]
        
        embedding = embedding / np.linalg.norm(embedding)
        return embedding
    
    def _compute_similarity(
        self,
        query_embedding: np.ndarray,
        doc_embedding: np.ndarray
    ) -> float:
        return float(np.dot(query_embedding, doc_embedding))