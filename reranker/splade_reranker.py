from abc import ABC
from typing import List, Dict, Any
from .rerankers import BaseReranker
import time
import numpy as np

class SpladeReranker(BaseReranker, ABC):
    """
    Splade重排序器
    
    使用稀疏向量进行重排序，通过学习文档的重要词权重来提高检索效果。
    """
    
    def __init__(self, model_name: str = 'naver/splade-cocondenser-ensembledistil', device: str = None):
        """
        初始化Splade重排序器
        
        Args:
            model_name: Splade模型名称
            device: 运行设备，如'cuda'或'cpu'
        """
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
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用Splade重排序
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        # 计算查询的稀疏表示
        query_sparse = self._get_sparse_representation(query)
        
        # 计算文档的稀疏表示并排序
        scores = []
        for doc in documents:
            doc_sparse = self._get_sparse_representation(doc['text'])
            score = self._compute_sparse_similarity(query_sparse, doc_sparse)
            scores.append(score)
        
        # 为文档添加分数
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        # 排序并返回top_k
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]
    
    def _get_sparse_representation(self, text: str) -> Dict[int, float]:
        """
        获取文本的稀疏表示
        
        Args:
            text: 输入文本
            
        Returns:
            稀疏表示，字典形式 {token_id: weight}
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
            # 获取logits
            logits = outputs.logits
            # 计算词权重
            weights = self.torch.max(logits, dim=2).values
            weights = self.torch.relu(weights)
        
        # 转换为稀疏表示
        sparse_repr = {}
        input_ids = encoded_input['input_ids'][0].cpu().numpy()
        weights = weights[0].cpu().numpy()
        
        for token_id, weight in zip(input_ids, weights):
            if weight > 0 and token_id not in [self.tokenizer.cls_token_id, self.tokenizer.sep_token_id, self.tokenizer.pad_token_id]:
                sparse_repr[token_id] = weight
        
        return sparse_repr
    
    def _compute_sparse_similarity(self, query_sparse: Dict[int, float], doc_sparse: Dict[int, float]) -> float:
        """
        计算两个稀疏表示之间的相似度
        
        Args:
            query_sparse: 查询的稀疏表示
            doc_sparse: 文档的稀疏表示
            
        Returns:
            相似度分数
        """
        # 计算点积
        dot_product = 0.0
        for token_id, q_weight in query_sparse.items():
            if token_id in doc_sparse:
                dot_product += q_weight * doc_sparse[token_id]
        
        # 计算归一化因子
        query_norm = np.sqrt(sum(w**2 for w in query_sparse.values()))
        doc_norm = np.sqrt(sum(w**2 for w in doc_sparse.values()))
        
        if query_norm == 0 or doc_norm == 0:
            return 0.0
        
        # 计算余弦相似度
        return dot_product / (query_norm * doc_norm)