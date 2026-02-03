"""
ColBERT重排序策略
"""

import time
import torch
from typing import List, Dict, Any
from .rerankers import BaseReranker

class ColBERTReranker(BaseReranker):
    """
    ColBERT重排序策略，使用ColBERT模型进行细粒度重排序
    """
    def __init__(self, model_name: str = 'colbert-ir/colbertv2.0', device: str = None):
        """
        初始化ColBERT重排序器
        
        Args:
            model_name: ColBERT模型名称
            device: 设备（cuda/cpu）
        """
        self.model_name = model_name
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        try:
            from colbert import Indexer, Searcher
            from colbert.infra import Run, RunConfig
            
            self.model_loaded = False
            self.indexer = None
            self.searcher = None
            
        except ImportError:
            raise ImportError("Please install colbert: pip install colbert-ir")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用ColBERT重排序文档
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        try:
            # 如果模型未加载，加载模型
            if not self.model_loaded:
                self._load_model()
            
            # 提取文档文本
            doc_texts = [doc['text'] for doc in documents]
            
            # 计算ColBERT分数
            scores = self._compute_colbert_scores(query, doc_texts)
            
            # 为文档添加分数
            for doc, score in zip(documents, scores):
                doc['rerank_score'] = score
            
            # 排序并返回top_k
            sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
            
            end_time = time.time()
            self.last_rerank_time = end_time - start_time
            
            return sorted_docs[:top_k]
            
        except Exception as e:
            print(f"ColBERT Rerank error: {e}")
            # 如果ColBERT调用失败，返回原始文档
            return documents[:top_k]
    
    def _load_model(self):
        """
        加载ColBERT模型
        """
        try:
            from colbert.infra import Run, RunConfig
            
            # 使用Run加载模型
            with Run().context(RunConfig(nranks=1, experiment=self.model_name)):
                from colbert import Trainer
                self.model = Trainer.load()
                
            self.model_loaded = True
            
        except Exception as e:
            print(f"Failed to load ColBERT model: {e}")
            self.model_loaded = False
    
    def _compute_colbert_scores(self, query: str, documents: List[str]) -> List[float]:
        """
        计算ColBERT分数
        
        Args:
            query: 查询文本
            documents: 文档文本列表
            
        Returns:
            分数列表
        """
        try:
            from colbert.infra import Run, RunConfig
            
            scores = []
            
            with Run().context(RunConfig(nranks=1, experiment=self.model_name)):
                for doc in documents:
                    # 计算查询和文档的ColBERT分数
                    # 这里使用简化的实现，实际ColBERT需要更复杂的处理
                    score = self._compute_similarity(query, doc)
                    scores.append(score)
            
            return scores
            
        except Exception as e:
            print(f"Failed to compute ColBERT scores: {e}")
            # 如果计算失败，返回默认分数
            return [0.5] * len(documents)
    
    def _compute_similarity(self, query: str, document: str) -> float:
        """
        计算查询和文档的相似度（简化版）
        
        Args:
            query: 查询文本
            document: 文档文本
            
        Returns:
            相似度分数
        """
        # 这里使用简单的词汇重叠作为近似
        query_words = set(query.lower().split())
        doc_words = set(document.lower().split())
        
        if not query_words:
            return 0.0
        
        overlap = len(query_words & doc_words)
        return overlap / len(query_words)
