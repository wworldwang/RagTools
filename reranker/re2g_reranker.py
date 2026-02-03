from abc import ABC
from typing import List, Dict, Any
from .rerankers import BaseReranker
import time
import numpy as np

class Re2GReranker(BaseReranker, ABC):
    """
    Re2G重排序器
    
    使用图神经网络进行重排序，通过构建文档之间的关系图来提高重排序效果。
    """
    
    def __init__(self, embedder=None, graph_window: int = 3):
        """
        初始化Re2G重排序器
        
        Args:
            embedder: 嵌入模型，用于计算文档嵌入
            graph_window: 构建图时考虑的窗口大小
        """
        super().__init__()
        self.embedder = embedder
        self.graph_window = graph_window
        
        # 尝试导入必要的库
        try:
            import networkx as nx
            self.nx = nx
        except ImportError:
            raise ImportError("Please install networkx: pip install networkx")
    
    def rerank(self, query: str, documents: List[Dict[str, Any]], top_k: int = 5) -> List[Dict[str, Any]]:
        """
        使用Re2G重排序
        
        Args:
            query: 查询文本
            documents: 文档列表
            top_k: 返回的文档数量
            
        Returns:
            重排序后的文档列表
        """
        start_time = time.time()
        
        # 计算文档嵌入
        if self.embedder:
            doc_embeddings = [self.embedder.embed(doc['text']) for doc in documents]
            query_embedding = self.embedder.embed(query)
        else:
            # 如果没有嵌入模型，使用TF-IDF作为替代
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer()
            texts = [doc['text'] for doc in documents]
            texts.append(query)
            tfidf_matrix = vectorizer.fit_transform(texts)
            doc_embeddings = tfidf_matrix[:-1].toarray()
            query_embedding = tfidf_matrix[-1].toarray()[0]
        
        # 构建文档关系图
        graph = self._build_graph(documents, doc_embeddings)
        
        # 计算图感知分数
        scores = self._compute_graph_scores(query, documents, graph, doc_embeddings, query_embedding)
        
        # 为文档添加分数
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        # 排序并返回top_k
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]
    
    def _build_graph(self, documents: List[Dict[str, Any]], doc_embeddings: List[np.ndarray]) -> 'nx.Graph':
        """
        构建文档关系图
        
        Args:
            documents: 文档列表
            doc_embeddings: 文档嵌入列表
            
        Returns:
            文档关系图
        """
        graph = self.nx.Graph()
        
        # 添加节点
        for i, doc in enumerate(documents):
            graph.add_node(i, text=doc['text'])
        
        # 添加边
        for i in range(len(documents)):
            for j in range(max(0, i - self.graph_window), min(len(documents), i + self.graph_window + 1)):
                if i != j:
                    # 计算文档相似度作为边权重
                    similarity = self._cosine_similarity(doc_embeddings[i], doc_embeddings[j])
                    if similarity > 0.1:  # 只添加相似度高于阈值的边
                        graph.add_edge(i, j, weight=similarity)
        
        return graph
    
    def _compute_graph_scores(self, query: str, documents: List[Dict[str, Any]], 
                            graph: 'nx.Graph', doc_embeddings: List[np.ndarray], 
                            query_embedding: np.ndarray) -> List[float]:
        """
        计算图感知分数
        
        Args:
            query: 查询文本
            documents: 文档列表
            graph: 文档关系图
            doc_embeddings: 文档嵌入列表
            query_embedding: 查询嵌入
            
        Returns:
            文档分数列表
        """
        scores = []
        
        for i, doc in enumerate(documents):
            # 基础相似度分数
            base_score = self._cosine_similarity(doc_embeddings[i], query_embedding)
            
            # 图结构分数
            graph_score = 0.0
            neighbors = list(graph.neighbors(i))
            
            if neighbors:
                # 计算邻居的平均相似度
                neighbor_scores = []
                for neighbor in neighbors:
                    neighbor_score = self._cosine_similarity(doc_embeddings[neighbor], query_embedding)
                    edge_weight = graph[i][neighbor]['weight']
                    neighbor_scores.append(neighbor_score * edge_weight)
                
                if neighbor_scores:
                    graph_score = np.mean(neighbor_scores)
            
            # 混合分数
            hybrid_score = base_score * 0.7 + graph_score * 0.3
            scores.append(hybrid_score)
        
        return scores
    
    def _cosine_similarity(self, vec1: np.ndarray, vec2: np.ndarray) -> float:
        """
        计算余弦相似度
        
        Args:
            vec1: 向量1
            vec2: 向量2
            
        Returns:
            余弦相似度
        """
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))