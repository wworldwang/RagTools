from abc import ABC
from typing import List, Dict, Any
from .rerankers import BaseReranker
import time
import numpy as np

class LambdaMART_Reranker(BaseReranker, ABC):
    """
    LambdaMART重排序器
    
    使用基于梯度提升决策树的排序算法，专门用于排序任务，使用Lambda梯度来指导树的构建。
    """
    
    def __init__(self, n_estimators: int = 100, max_depth: int = 5, learning_rate: float = 0.1):
        """
        初始化LambdaMART重排序器
        
        Args:
            n_estimators: 决策树数量
            max_depth: 决策树最大深度
            learning_rate: 学习率
        """
        super().__init__()
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.trees = []
        
        # 尝试导入必要的库
        try:
            from sklearn.tree import DecisionTreeRegressor
            self.DecisionTreeRegressor = DecisionTreeRegressor
        except ImportError:
            raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用LambdaMART重排序
        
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
        
        # 训练模型
        if not self.trees:
            self._train(features)
        
        # 预测分数
        scores = self._predict(features)
        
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
            
            # 4. BM25特征（简化版）
            bm25_score = self._calculate_bm25(query, doc['text'])
            doc_features.append(bm25_score)
            
            features.append(doc_features)
        
        return np.array(features)
    
    def _calculate_bm25(self, query: str, document: str, k1: float = 1.5, b: float = 0.75) -> float:
        """
        计算简化版BM25分数
        
        Args:
            query: 查询文本
            document: 文档文本
            k1: BM25参数
            b: BM25参数
            
        Returns:
            BM25分数
        """
        query_terms = query.lower().split()
        doc_terms = document.lower().split()
        doc_length = len(doc_terms)
        avg_doc_length = doc_length  # 简化处理
        
        score = 0.0
        for term in query_terms:
            term_freq = doc_terms.count(term)
            if term_freq > 0:
                idf = 1.0  # 简化处理
                numerator = term_freq * (k1 + 1)
                denominator = term_freq + k1 * (1 - b + b * doc_length / avg_doc_length)
                score += idf * numerator / denominator
        
        return score
    
    def _train(self, features: np.ndarray):
        """
        训练LambdaMART模型
        
        Args:
            features: 特征矩阵
        """
        # 初始化分数
        scores = np.zeros(len(features))
        
        for _ in range(self.n_estimators):
            # 计算Lambda梯度
            lambda_grad = self._calculate_lambda(features, scores)
            
            # 训练决策树
            tree = self.DecisionTreeRegressor(max_depth=self.max_depth)
            tree.fit(features, lambda_grad)
            
            # 更新分数
            tree_predictions = tree.predict(features)
            scores += self.learning_rate * tree_predictions
            
            # 保存树
            self.trees.append(tree)
    
    def _calculate_lambda(self, features: np.ndarray, scores: np.ndarray) -> np.ndarray:
        """
        计算Lambda梯度
        
        Args:
            features: 特征矩阵
            scores: 当前分数
            
        Returns:
            Lambda梯度
        """
        # 简化版Lambda计算
        # 实际的LambdaMART会使用更复杂的计算，包括NDCG等指标
        lambda_grad = np.zeros(len(scores))
        
        # 计算两两文档之间的梯度
        for i in range(len(scores)):
            for j in range(i+1, len(scores)):
                # 假设i应该排在j前面
                if i < j:
                    # 计算梯度
                    diff = scores[i] - scores[j]
                    lambda_ij = 1.0 / (1.0 + np.exp(diff))
                    lambda_grad[i] += lambda_ij
                    lambda_grad[j] -= lambda_ij
        
        return lambda_grad
    
    def _predict(self, features: np.ndarray) -> np.ndarray:
        """
        预测分数
        
        Args:
            features: 特征矩阵
            
        Returns:
            预测分数
        """
        scores = np.zeros(len(features))
        
        for tree in self.trees:
            scores += self.learning_rate * tree.predict(features)
        
        return scores