from abc import ABC
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker
import time
import numpy as np


class SpladeReranker(BaseReranker, ABC):
    def __init__(
        self,
        model_name: str = 'naver/splade-cocondenser-ensembledistil',
        device: Optional[str] = None
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoTokenizer, AutoModelForMaskedLM
            import torch
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForMaskedLM.from_pretrained(model_name)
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
        
        query_sparse = self._get_sparse_representation(query)
        
        scores: List[float] = []
        for doc in documents:
            doc_sparse = self._get_sparse_representation(doc['text'])
            score = self._compute_sparse_similarity(query_sparse, doc_sparse)
            scores.append(score)
        
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]
    
    def _get_sparse_representation(self, text: str) -> Dict[int, float]:
        encoded_input = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        ).to(self.device)
        
        with self.torch.no_grad():
            outputs = self.model(**encoded_input)
            logits = outputs.logits
            weights = self.torch.max(logits, dim=2).values
            weights = self.torch.relu(weights)
        
        sparse_repr: Dict[int, float] = {}
        input_ids = encoded_input['input_ids'][0].cpu().numpy()
        weights = weights[0].cpu().numpy()
        
        for token_id, weight in zip(input_ids, weights):
            if weight > 0 and token_id not in [self.tokenizer.cls_token_id, self.tokenizer.sep_token_id, self.tokenizer.pad_token_id]:
                sparse_repr[int(token_id)] = float(weight)
        
        return sparse_repr
    
    def _compute_sparse_similarity(
        self,
        query_sparse: Dict[int, float],
        doc_sparse: Dict[int, float]
    ) -> float:
        dot_product = 0.0
        for token_id, q_weight in query_sparse.items():
            if token_id in doc_sparse:
                dot_product += q_weight * doc_sparse[token_id]
        
        query_norm = np.sqrt(sum(w**2 for w in query_sparse.values()))
        doc_norm = np.sqrt(sum(w**2 for w in doc_sparse.values()))
        
        if query_norm == 0 or doc_norm == 0:
            return 0.0
        
        return dot_product / (query_norm * doc_norm)