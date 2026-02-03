from abc import ABC
from typing import List, Dict, Any
from .rerankers import BaseReranker
import time

class DistilBERT_Reranker(BaseReranker, ABC):
    """
    DistilBERT重排序器
    
    使用DistilBERT模型进行重排序，这是BERT的一个轻量级版本，提供更快的推理速度。
    """
    
    def __init__(self, model_name: str = 'distilbert-base-uncased', device: str = None):
        """
        初始化DistilBERT重排序器
        
        Args:
            model_name: DistilBERT模型名称
            device: 运行设备，如'cuda'或'cpu'
        """
        super().__init__()
        try:
            from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
            import torch
            
            self.tokenizer = DistilBertTokenizer.from_pretrained(model_name)
            self.model = DistilBertForSequenceClassification.from_pretrained(model_name, num_labels=1)
            self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(self.device)
            self.model.eval()
            self.torch = torch
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用DistilBERT重排序
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        # 准备输入
        inputs = []
        for doc in documents:
            input_text = f"{query} [SEP] {doc['text']}"
            inputs.append(input_text)
        
        # 批量处理
        batch_size = 32
        scores = []
        
        for i in range(0, len(inputs), batch_size):
            batch_inputs = inputs[i:i+batch_size]
            
            # 编码输入
            encoded_inputs = self.tokenizer(
                batch_inputs,
                padding=True,
                truncation=True,
                max_length=512,
                return_tensors='pt'
            ).to(self.device)
            
            # 推理
            with self.torch.no_grad():
                outputs = self.model(**encoded_inputs)
                batch_scores = outputs.logits.squeeze().cpu().numpy().tolist()
                
                if isinstance(batch_scores, float):
                    batch_scores = [batch_scores]
                
                scores.extend(batch_scores)
        
        # 为文档添加分数
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        # 排序并返回top_k
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]