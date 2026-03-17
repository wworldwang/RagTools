from abc import ABC
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker
import time
import numpy as np


class DeepCTReranker(BaseReranker, ABC):
    def __init__(
        self,
        model_name: str = 'castorini/deepct-msmarco-passage',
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
        
        query_term_weights = self._get_term_weights(query)
        
        scores: List[float] = []
        for doc in documents:
            doc_term_weights = self._get_term_weights(doc['text'])
            score = self._compute_term_weighted_similarity(query_term_weights, doc_term_weights)
            scores.append(score)
        
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]
    
    def _get_term_weights(self, text: str) -> Dict[str, float]:
        encoded_input = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors='pt'
        ).to(self.device)
        
        with self.torch.no_grad():
            outputs = self.model(**encoded_input)
            if hasattr(outputs, 'logits'):
                weights = outputs.logits.squeeze().cpu().numpy()
            else:
                weights = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
        
        term_weights: Dict[str, float] = {}
        input_ids = encoded_input['input_ids'][0].cpu().numpy()
        
        for token_id, weight in zip(input_ids, weights):
            term = self.tokenizer.decode([token_id])
            if term not in [self.tokenizer.cls_token, self.tokenizer.sep_token, self.tokenizer.pad_token]:
                term = term.replace('##', '')
                if term:
                    if term in term_weights:
                        term_weights[term] += float(weight)
                    else:
                        term_weights[term] = float(weight)
        
        return term_weights
    
    def _compute_term_weighted_similarity(
        self,
        query_term_weights: Dict[str, float],
        doc_term_weights: Dict[str, float]
    ) -> float:
        dot_product = 0.0
        for term, q_weight in query_term_weights.items():
            if term in doc_term_weights:
                dot_product += q_weight * doc_term_weights[term]
        
        query_norm = np.sqrt(sum(w**2 for w in query_term_weights.values()))
        doc_norm = np.sqrt(sum(w**2 for w in doc_term_weights.values()))
        
        if query_norm == 0 or doc_norm == 0:
            return 0.0
        
        return dot_product / (query_norm * doc_norm)