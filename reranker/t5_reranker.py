from abc import ABC
from typing import List, Dict, Any
from .rerankers import BaseReranker
import time

class T5Reranker(BaseReranker, ABC):
    """
    T5重排序器
    
    使用T5模型进行重排序，这是一种文本到文本的Transformer模型，可以用于各种NLP任务。
    """
    
    def __init__(self, model_name: str = 't5-small', device: str = None):
        """
        初始化T5重排序器
        
        Args:
            model_name: T5模型名称
            device: 运行设备，如'cuda'或'cpu'
        """
        super().__init__()
        try:
            from transformers import T5Tokenizer, T5ForConditionalGeneration
            import torch
            
            self.tokenizer = T5Tokenizer.from_pretrained(model_name)
            self.model = T5ForConditionalGeneration.from_pretrained(model_name)
            self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
            self.model.to(self.device)
            self.model.eval()
            self.torch = torch
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用T5重排序
        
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
            input_text = f"rerank: {query} context: {doc['text']}"
            inputs.append(input_text)
        
        # 批量处理
        batch_size = 16  # T5模型较大，使用较小的批量大小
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
                # 使用T5生成相关性分数
                outputs = self.model.generate(
                    **encoded_inputs,
                    max_length=10,
                    num_return_sequences=1
                )
                
                # 解码输出并转换为分数
                for output in outputs:
                    decoded = self.tokenizer.decode(output, skip_special_tokens=True)
                    # 尝试将输出转换为分数
                    try:
                        score = float(decoded.strip())
                    except ValueError:
                        # 如果输出不是数字，使用默认分数
                        score = 0.0
                    scores.append(score)
        
        # 为文档添加分数
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        # 排序并返回top_k
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]