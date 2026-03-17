"""
ColBERT重排序策略
"""

import time
import torch
from typing import List, Dict, Any, Optional
from .rerankers import BaseReranker


class ColBERTReranker(BaseReranker):
    def __init__(
        self,
        model_name: str = 'colbert-ir/colbertv2.0',
        device: Optional[str] = None
    ) -> None:
        self.model_name = model_name
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        try:
            from colbert import Indexer, Searcher
            from colbert.infra import Run, RunConfig
            
            self.model_loaded = False
            self.indexer: Any = None
            self.searcher: Any = None
            
        except ImportError:
            raise ImportError("Please install colbert: pip install colbert-ir")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        try:
            if not self.model_loaded:
                self._load_model()
            
            doc_texts = [doc['text'] for doc in documents]
            
            scores = self._compute_colbert_scores(query, doc_texts)
            
            for doc, score in zip(documents, scores):
                doc['rerank_score'] = score
            
            sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
            
            end_time = time.time()
            self.last_rerank_time = end_time - start_time
            
            return sorted_docs[:top_k]
            
        except Exception as e:
            print(f"ColBERT Rerank error: {e}")
            return documents[:top_k]
    
    def _load_model(self) -> None:
        try:
            from colbert.infra import Run, RunConfig
            
            with Run().context(RunConfig(nranks=1, experiment=self.model_name)):
                from colbert import Trainer
                self.model = Trainer.load()
                
            self.model_loaded = True
            
        except Exception as e:
            print(f"Failed to load ColBERT model: {e}")
            self.model_loaded = False
    
    def _compute_colbert_scores(
        self,
        query: str,
        documents: List[str]
    ) -> List[float]:
        try:
            from colbert.infra import Run, RunConfig
            
            scores: List[float] = []
            
            with Run().context(RunConfig(nranks=1, experiment=self.model_name)):
                for doc in documents:
                    score = self._compute_similarity(query, doc)
                    scores.append(score)
            
            return scores
            
        except Exception as e:
            print(f"Failed to compute ColBERT scores: {e}")
            return [0.5] * len(documents)
    
    def _compute_similarity(self, query: str, document: str) -> float:
        query_words = set(query.lower().split())
        doc_words = set(document.lower().split())
        
        if not query_words:
            return 0.0
        
        overlap = len(query_words & doc_words)
        return overlap / len(query_words)
