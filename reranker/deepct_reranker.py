from abc import ABC
from typing import List, Dict, Any
from .rerankers import BaseReranker
import time
import numpy as np

class DeepCTReranker(BaseReranker, ABC):
    """
    DeepCT重排序器
    
    使用基于上下文的术语权重学习模型进行重排序，通过深度神经网络来学习文档中术语的重要性。
    """
    
    def __init__(self, model_name: str = 'castorini/deepct-msmarco-passage', device: str = None):
        """
        初始化DeepCT重排序器
        
        Args:
            model_name: DeepCT模型名称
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
        使用DeepCT重排序
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        # 计算查询的术语权重
        query_term_weights = self._get_term_weights(query)
        
        # 计算文档的术语权重并排序
        scores = []
        for doc in documents:
            doc_term_weights = self._get_term_weights(doc['text'])
            score = self._compute_term_weighted_similarity(query_term_weights, doc_term_weights)
            scores.append(score)
        
        # 为文档添加分数
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        # 排序并返回top_k
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]
    
    def _get_term_weights(self, text: str) -> Dict[str, float]:
        """
        获取文本中术语的权重
        
        Args:
            text: 输入文本
            
        Returns:
            术语权重字典 {term: weight}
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
            # 获取术语权重
            if hasattr(outputs, 'logits'):
                # 如果模型返回logits，使用它们作为权重
                weights = outputs.logits.squeeze().cpu().numpy()
            else:
                # 否则使用最后一层隐藏状态的平均值作为权重
                weights = outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()
        
        # 转换为术语权重字典
        term_weights = {}
        input_ids = encoded_input['input_ids'][0].cpu().numpy()
        
        for token_id, weight in zip(input_ids, weights):
            term = self.tokenizer.decode([token_id])
            if term not in [self.tokenizer.cls_token, self.tokenizer.sep_token, self.tokenizer.pad_token]:
                # 去除特殊token
                term = term.replace('##', '')  # 处理分词后的子词
                if term:
                    if term in term_weights:
                        term_weights[term] += weight
                    else:
                        term_weights[term] = weight
        
        return term_weights
    
    def _compute_term_weighted_similarity(self, query_term_weights: Dict[str, float], doc_term_weights: Dict[str, float]) -> float:
        """
        计算基于术语权重的相似度
        
        Args:
            query_term_weights: 查询的术语权重
            doc_term_weights: 文档的术语权重
            
        Returns:
            相似度分数
        """
        # 计算点积
        dot_product = 0.0
        for term, q_weight in query_term_weights.items():
            if term in doc_term_weights:
                dot_product += q_weight * doc_term_weights[term]
        
        # 计算归一化因子
        query_norm = np.sqrt(sum(w**2 for w in query_term_weights.values()))
        doc_norm = np.sqrt(sum(w**2 for w in doc_term_weights.values()))
        
        if query_norm == 0 or doc_norm == 0:
            return 0.0
        
        # 计算余弦相似度
        return dot_product / (query_norm * doc_norm)