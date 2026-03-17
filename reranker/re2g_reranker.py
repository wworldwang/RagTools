from abc import ABC
from typing import List, Dict, Any, Optional, TYPE_CHECKING
from .rerankers import BaseReranker
import time
import numpy as np

if TYPE_CHECKING:
    import networkx as nx


class Re2GReranker(BaseReranker, ABC):
    def __init__(
        self,
        embedder: Optional[Any] = None,
        graph_window: int = 3
    ) -> None:
        super().__init__()
        self.embedder = embedder
        self.graph_window = graph_window
        
        try:
            import networkx as nx
            self.nx = nx
        except ImportError:
            raise ImportError("Please install networkx: pip install networkx")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        if self.embedder:
            doc_embeddings = [self.embedder.embed(doc['text']) for doc in documents]
            query_embedding = self.embedder.embed(query)
        else:
            from sklearn.feature_extraction.text import TfidfVectorizer
            vectorizer = TfidfVectorizer()
            texts = [doc['text'] for doc in documents]
            texts.append(query)
            tfidf_matrix = vectorizer.fit_transform(texts)
            doc_embeddings = tfidf_matrix[:-1].toarray()
            query_embedding = tfidf_matrix[-1].toarray()[0]
        
        graph = self._build_graph(documents, doc_embeddings)
        
        scores = self._compute_graph_scores(query, documents, graph, doc_embeddings, query_embedding)
        
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]
    
    def _build_graph(
        self,
        documents: List[Dict[str, Any]],
        doc_embeddings: List[np.ndarray]
    ) -> 'nx.Graph':
        graph = self.nx.Graph()
        
        for i, doc in enumerate(documents):
            graph.add_node(i, text=doc['text'])
        
        for i in range(len(documents)):
            for j in range(max(0, i - self.graph_window), min(len(documents), i + self.graph_window + 1)):
                if i != j:
                    similarity = self._cosine_similarity(doc_embeddings[i], doc_embeddings[j])
                    if similarity > 0.1:
                        graph.add_edge(i, j, weight=similarity)
        
        return graph
    
    def _compute_graph_scores(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        graph: 'nx.Graph',
        doc_embeddings: List[np.ndarray],
        query_embedding: np.ndarray
    ) -> List[float]:
        scores: List[float] = []
        
        for i, doc in enumerate(documents):
            base_score = self._cosine_similarity(doc_embeddings[i], query_embedding)
            
            graph_score = 0.0
            neighbors = list(graph.neighbors(i))
            
            if neighbors:
                neighbor_scores: List[float] = []
                for neighbor in neighbors:
                    neighbor_score = self._cosine_similarity(doc_embeddings[neighbor], query_embedding)
                    edge_weight = graph[i][neighbor]['weight']
                    neighbor_scores.append(neighbor_score * edge_weight)
                
                if neighbor_scores:
                    graph_score = np.mean(neighbor_scores)
            
            hybrid_score = base_score * 0.7 + graph_score * 0.3
            scores.append(hybrid_score)
        
        return scores
    
    def _cosine_similarity(
        self,
        vec1: np.ndarray,
        vec2: np.ndarray
    ) -> float:
        vec1 = np.array(vec1)
        vec2 = np.array(vec2)
        
        dot_product = np.dot(vec1, vec2)
        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        return float(dot_product / (norm1 * norm2))