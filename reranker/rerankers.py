from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
import numpy as np
import time


class BaseReranker(ABC):
    def __init__(self) -> None:
        self.last_rerank_time: float = 0.0
    
    @abstractmethod
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        pass
    
    def batch_rerank(
        self,
        queries: List[str],
        documents_list: List[List[Dict[str, Any]]],
        top_k: int = 5
    ) -> List[List[Dict[str, Any]]]:
        results: List[List[Dict[str, Any]]] = []
        for query, documents in zip(queries, documents_list):
            result = self.rerank(query, documents, top_k)
            results.append(result)
        return results


class CrossEncoderReranker(BaseReranker):
    def __init__(
        self,
        model_name: str = 'cross-encoder/ms-marco-MiniLM-L-6-v2',
        device: Optional[str] = None
    ) -> None:
        super().__init__()
        try:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(model_name)
        except ImportError:
            raise ImportError("Please install sentence-transformers: pip install sentence-transformers")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        pairs = [(query, doc['text']) for doc in documents]
        scores = self.model.predict(pairs)
        
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]


class TFIDFReranker(BaseReranker):
    def __init__(self) -> None:
        super().__init__()
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer()
        except ImportError:
            raise ImportError("Please install scikit-learn: pip install scikit-learn")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        texts = [doc['text'] for doc in documents]
        texts.append(query)
        
        tfidf_matrix = self.vectorizer.fit_transform(texts)
        
        query_vector = tfidf_matrix[-1]
        doc_vectors = tfidf_matrix[:-1]
        
        similarities = np.dot(doc_vectors.toarray(), query_vector.toarray().T).flatten()
        
        for doc, score in zip(documents, similarities):
            doc['rerank_score'] = float(score)
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]


class BM25Reranker(BaseReranker):
    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25
    ) -> None:
        super().__init__()
        self.k1 = k1
        self.b = b
        self.epsilon = epsilon
        try:
            from rank_bm25 import BM25Okapi, BM25L, BM25Plus
            self.bm25 = None
        except ImportError:
            raise ImportError("Please install rank-bm25: pip install rank-bm25")
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        tokenized_docs = [doc['text'].split() for doc in documents]
        
        from rank_bm25 import BM25Okapi
        bm25 = BM25Okapi(tokenized_docs, k1=self.k1, b=self.b, epsilon=self.epsilon)
        
        tokenized_query = query.split()
        
        scores = bm25.get_scores(tokenized_query)
        
        for doc, score in zip(documents, scores):
            doc['rerank_score'] = float(score)
        
        sorted_docs = sorted(documents, key=lambda x: x['rerank_score'], reverse=True)
        
        self.last_rerank_time = time.time() - start_time
        return sorted_docs[:top_k]


class HybridReranker(BaseReranker):
    def __init__(
        self,
        cross_encoder_weight: float = 0.7,
        bm25_weight: float = 0.3
    ) -> None:
        super().__init__()
        self.cross_encoder_weight = cross_encoder_weight
        self.bm25_weight = bm25_weight
        self.cross_encoder = CrossEncoderReranker()
        self.bm25_reranker = BM25Reranker()
    
    def rerank(
        self,
        query: str,
        documents: List[Dict[str, Any]],
        top_k: int = 5
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        cross_encoder_results = self.cross_encoder.rerank(query, documents.copy(), top_k * 2)
        bm25_results = self.bm25_reranker.rerank(query, documents.copy(), top_k * 2)
        
        hybrid_results = self._combine_results(cross_encoder_results, bm25_results)
        
        self.last_rerank_time = time.time() - start_time
        return hybrid_results[:top_k]
    
    def _combine_results(
        self,
        cross_encoder_results: List[Dict[str, Any]],
        bm25_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        doc_scores: Dict[str, Dict[str, Any]] = {}
        
        cross_encoder_scores = [doc['rerank_score'] for doc in cross_encoder_results]
        cross_encoder_min = min(cross_encoder_scores)
        cross_encoder_max = max(cross_encoder_scores)
        cross_encoder_range = cross_encoder_max - cross_encoder_min if cross_encoder_max > cross_encoder_min else 1
        
        for doc in cross_encoder_results:
            normalized_score = (doc['rerank_score'] - cross_encoder_min) / cross_encoder_range
            doc_scores[doc['id']] = {
                'cross_encoder': normalized_score,
                'bm25': 0,
                'text': doc['text'],
                'metadata': doc['metadata']
            }
        
        bm25_scores = [doc['rerank_score'] for doc in bm25_results]
        bm25_min = min(bm25_scores)
        bm25_max = max(bm25_scores)
        bm25_range = bm25_max - bm25_min if bm25_max > bm25_min else 1
        
        for doc in bm25_results:
            normalized_score = (doc['rerank_score'] - bm25_min) / bm25_range
            if doc['id'] in doc_scores:
                doc_scores[doc['id']]['bm25'] = normalized_score
            else:
                doc_scores[doc['id']] = {
                    'cross_encoder': 0,
                    'bm25': normalized_score,
                    'text': doc['text'],
                    'metadata': doc['metadata']
                }
        
        hybrid_results: List[Dict[str, Any]] = []
        for doc_id, scores in doc_scores.items():
            hybrid_score = self.cross_encoder_weight * scores['cross_encoder'] + self.bm25_weight * scores['bm25']
            hybrid_results.append({
                'id': doc_id,
                'text': scores['text'],
                'rerank_score': hybrid_score,
                'metadata': scores['metadata']
            })
        
        return sorted(hybrid_results, key=lambda x: x['rerank_score'], reverse=True)


class RerankerFactory:
    @staticmethod
    def get_reranker(reranker_type: str, **kwargs: Any) -> BaseReranker:
        if reranker_type == 'cross-encoder':
            return CrossEncoderReranker(**kwargs)
        elif reranker_type == 'tf-idf':
            return TFIDFReranker(**kwargs)
        elif reranker_type == 'bm25':
            return BM25Reranker(**kwargs)
        elif reranker_type == 'hybrid':
            return HybridReranker(**kwargs)
        elif reranker_type == 'cohere':
            from .cohere_reranker import CohereReranker
            return CohereReranker(**kwargs)
        elif reranker_type == 'llm':
            from .llm_reranker import LLMReranker
            return LLMReranker(**kwargs)
        elif reranker_type == 'colbert':
            from .colbert_reranker import ColBERTReranker
            return ColBERTReranker(**kwargs)
        elif reranker_type == 'diversity':
            from .diversity_reranker import DiversityReranker
            return DiversityReranker(**kwargs)
        elif reranker_type == 'mmr':
            from .mmr_reranker import MMRReranker
            return MMRReranker(**kwargs)
        elif reranker_type == 'semantic':
            from .semantic_reranker import SemanticReranker
            return SemanticReranker(**kwargs)
        elif reranker_type == 'multi-criteria':
            from .multi_criteria_reranker import MultiCriteriaReranker
            return MultiCriteriaReranker(**kwargs)
        elif reranker_type == 'distilbert':
            from .distilbert_reranker import DistilBERT_Reranker
            return DistilBERT_Reranker(**kwargs)
        elif reranker_type == 'electra':
            from .electra_reranker import ElectraReranker
            return ElectraReranker(**kwargs)
        elif reranker_type == 't5':
            from .t5_reranker import T5Reranker
            return T5Reranker(**kwargs)
        elif reranker_type == 're2g':
            from .re2g_reranker import Re2GReranker
            return Re2GReranker(**kwargs)
        elif reranker_type == 'ance':
            from .ance_reranker import ANCEReranker
            return ANCEReranker(**kwargs)
        elif reranker_type == 'splade':
            from .splade_reranker import SpladeReranker
            return SpladeReranker(**kwargs)
        elif reranker_type == 'deepct':
            from .deepct_reranker import DeepCTReranker
            return DeepCTReranker(**kwargs)
        elif reranker_type == 'bert-wwm':
            from .bert_wwm_reranker import BERTWWMReranker
            return BERTWWMReranker(**kwargs)
        elif reranker_type == 'adarank':
            from .adarank_reranker import AdaRankReranker
            return AdaRankReranker(**kwargs)
        elif reranker_type == 'lambdamart':
            from .lambdamart_reranker import LambdaMART_Reranker
            return LambdaMART_Reranker(**kwargs)
        else:
            raise ValueError(f"Unsupported reranker type: {reranker_type}")


def create_reranker(reranker_type: str, **kwargs: Any) -> BaseReranker:
    return RerankerFactory.get_reranker(reranker_type, **kwargs)
