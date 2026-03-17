from abc import ABC
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker
import time
import numpy as np


class BERTWWMReranker(BaseReranker, ABC):
    def __init__(
        self,
        model_name: str = 'hfl/chinese-bert-wwm-ext',
        device: Optional[str] = None
    ) -> None:
        super().__init__()
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            import torch
            
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=1)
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
        
        inputs: List[str] = []
        for doc in documents:
            input_text = f"{query} [SEP] {doc['text']}"
            inputs.append(input_text)
        
        batch_size = 32
        scores: List[float] = []
        
        for i in range(0, len(inputs), batch_size):
            batch_inputs = inputs[i:i+batch_size]
            
            encoded_inputs = self.tokenizer(
                batch_inputs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            ).to(self.device)
            
            with self.torch.no_grad():
                outputs = self.model(**encoded_inputs)
                batch_scores = outputs.logits.squeeze().cpu().numpy().tolist()
                
                if isinstance(batch_scores, float):
                    batch_scores = [batch_scores]
                
                scores.extend(batch_scores)
        
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]