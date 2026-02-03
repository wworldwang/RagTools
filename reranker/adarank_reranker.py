from abc import ABC
from typing import List, Dict, Any
from .rerankers import BaseReranker
import time
import numpy as np

class AdaRankReranker(BaseReranker, ABC):
    """
    AdaRank重排序器
    
    使用基于梯度下降的排序融合算法，自动调整不同特征的权重，以最大化排序性能指标。
    """
    
    def __init__(self, feature_extractors=None, max_iterations: int = 100, learning_rate: float = 0.01):
        """
        初始化AdaRank重排序器
        
        Args:
            feature_extractors: 特征提取器列表
            max_iterations: 最大迭代次数
            learning_rate: 学习率
        """
        super().__init__()
        self.feature_extractors = feature_extractors or []
        self.max_iterations = max_iterations
        self.learning_rate = learning_rate
        self.weights = None
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用AdaRank重排序
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        # 提取特征
        features = self._extract_features(query, documents)
        
        # 学习权重
        if self.weights is None or len(self.weights) != features.shape[1]:
            self.weights = self._learn_weights(features)
        
        # 计算加权分数
        scores = np.dot(features, self.weights)
        
        # 为文档添加分数
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        # 排序并返回top_k
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]
    
    def _extract_features(self, query: str, documents: List[Dict[str, Any]]) -> np.ndarray:
        """
        提取文档特征
        
        Args:
            query: 查询文本
            documents: 文档列表
            
        Returns:
            特征矩阵
        """
        features = []
        
        for doc in documents:
            doc_features = []
            
            # 基本特征
            # 1. 词重叠特征
            query_words = set(query.lower().split())
            doc_words = set(doc['text'].lower().split())
            word_overlap = len(query_words.intersection(doc_words)) / len(query_words) if query_words else 0
            doc_features.append(word_overlap)
            
            # 2. 长度特征
            doc_length = len(doc['text'])
            doc_features.append(doc_length)
            
            # 3. 位置特征（如果有）
            if 'metadata' in doc and 'position' in doc['metadata']:
                position = doc['metadata']['position']
                doc_features.append(1.0 / (position + 1))
            else:
                doc_features.append(0.5)
            
            # 使用自定义特征提取器
            for extractor in self.feature_extractors:
                feature = extractor.extract(query, doc)
                doc_features.append(feature)
            
            features.append(doc_features)
        
        return np.array(features)
    
    def _learn_weights(self, features: np.ndarray) -> np.ndarray:
        """
        学习特征权重
        
        Args:
            features: 特征矩阵
            
        Returns:
            学习到的权重
        """
        num_features = features.shape[1]
        weights = np.ones(num_features) / num_features
        
        for _ in range(self.max_iterations):
            # 计算当前分数
            scores = np.dot(features, weights)
            ranks = np.argsort(-scores)
            
            # 计算梯度
            gradient = np.zeros(num_features)
            for i in range(len(ranks)):
                for j in range(i+1, len(ranks)):
                    # 假设i应该排在j前面
                    if i < j:
                        # 计算特征差异
                        feature_diff = features[ranks[i]] - features[ranks[j]]
                        # 计算梯度
                        gradient += feature_diff
            
            # 更新权重
            weights += self.learning_rate * gradient
            # 归一化权重
            weights = np.maximum(0, weights)  # 确保权重非负
            if np.sum(weights) > 0:
                weights /= np.sum(weights)
        
        return weights