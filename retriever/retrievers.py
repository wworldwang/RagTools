from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, TYPE_CHECKING
import numpy as np
import time

if TYPE_CHECKING:
    from embedding import BaseEmbedder
    from vector import BaseVectorStore


class BaseRetriever(ABC):
    def __init__(self) -> None:
        self.last_retrieve_time: float = 0.0
        self.cache_enabled: bool = False
        self._cache: Dict[str, List[Dict[str, Any]]] = {}
    
    @abstractmethod
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        pass
    
    def batch_retrieve(
        self,
        queries: List[str],
        top_k: int = 5
    ) -> List[List[Dict[str, Any]]]:
        results: List[List[Dict[str, Any]]] = []
        for query in queries:
            result = self.retrieve(query, top_k)
            results.append(result)
        return results
    
    def enable_cache(self) -> None:
        self.cache_enabled = True
    
    def disable_cache(self) -> None:
        self.cache_enabled = False
        self._cache.clear()
    
    def clear_cache(self) -> None:
        self._cache.clear()
    
    def _get_cache_key(
        self,
        query: str,
        top_k: int,
        **kwargs: Any
    ) -> str:
        return f"{query}_{top_k}_{sorted(kwargs.items())}"


class VectorRetriever(BaseRetriever):
    def __init__(
        self,
        embedder: 'BaseEmbedder',
        vector_store: 'BaseVectorStore'
    ) -> None:
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.max_retries: int = 3
        self.retry_delay: float = 1.0
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        for attempt in range(self.max_retries):
            try:
                query_embedding = self.embedder.embed(query)
                results = self.vector_store.search(query_embedding, top_k)
                
                if self.cache_enabled:
                    cache_key = self._get_cache_key(query, top_k, **kwargs)
                    self._cache[cache_key] = results
                
                self.last_retrieve_time = time.time() - start_time
                return results
            except Exception as e:
                if attempt == self.max_retries - 1:
                    raise
                time.sleep(self.retry_delay * (attempt + 1))
        
        return []


class HybridRetriever(BaseRetriever):
    def __init__(
        self,
        embedder: 'BaseEmbedder',
        vector_store: 'BaseVectorStore',
        vector_weight: float = 0.7,
        keyword_weight: float = 0.3
    ) -> None:
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.vector_weight = vector_weight
        self.keyword_weight = keyword_weight
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        query_embedding = self.embedder.embed(query)
        vector_results = self.vector_store.search(query_embedding, top_k * 2)
        
        keyword_results = self._keyword_search(query, vector_results)
        
        hybrid_results = self._rank_hybrid_results(vector_results, keyword_results)
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = hybrid_results
        
        self.last_retrieve_time = time.time() - start_time
        return hybrid_results[:top_k]
    
    def _keyword_search(
        self,
        query: str,
        candidates: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        query_terms = set(query.lower().split())
        
        for candidate in candidates:
            text_terms = set(candidate['text'].lower().split())
            common_terms = query_terms.intersection(text_terms)
            score = len(common_terms) / len(query_terms) if query_terms else 0
            results.append({
                'id': candidate['id'],
                'text': candidate['text'],
                'score': score,
                'metadata': candidate['metadata']
            })
        
        return sorted(results, key=lambda x: x['score'], reverse=True)
    
    def _rank_hybrid_results(
        self,
        vector_results: List[Dict[str, Any]],
        keyword_results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        doc_scores: Dict[str, Dict[str, Any]] = {}
        for result in vector_results:
            doc_scores[result['id']] = {'vector': result['score'], 'keyword': 0, 'text': result['text'], 'metadata': result['metadata']}
        
        for result in keyword_results:
            if result['id'] in doc_scores:
                doc_scores[result['id']]['keyword'] = result['score']
            else:
                doc_scores[result['id']] = {'vector': 0, 'keyword': result['score'], 'text': result['text'], 'metadata': result['metadata']}
        
        hybrid_results: List[Dict[str, Any]] = []
        if doc_scores:
            max_vector = max([s['vector'] for s in doc_scores.values()])
            max_keyword = max([s['keyword'] for s in doc_scores.values()])
            
            for doc_id, scores in doc_scores.items():
                vector_score = scores['vector'] / max_vector if max_vector > 0 else 0
                keyword_score = scores['keyword'] / max_keyword if max_keyword > 0 else 0
                
                final_score = self.vector_weight * vector_score + self.keyword_weight * keyword_score
                hybrid_results.append({
                    'id': doc_id,
                    'text': scores['text'],
                    'score': final_score,
                    'metadata': scores['metadata']
                })
        
        return sorted(hybrid_results, key=lambda x: x['score'], reverse=True)


class MultiQueryRetriever(BaseRetriever):
    def __init__(
        self,
        embedder: 'BaseEmbedder',
        vector_store: 'BaseVectorStore',
        num_queries: int = 4
    ) -> None:
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.num_queries = num_queries
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        queries = self._generate_queries(query)
        
        all_results: List[Dict[str, Any]] = []
        for q in queries:
            query_embedding = self.embedder.embed(q)
            results = self.vector_store.search(query_embedding, top_k)
            all_results.extend(results)
        
        unique_results = self._deduplicate_and_rank(all_results)
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = unique_results
        
        self.last_retrieve_time = time.time() - start_time
        return unique_results[:top_k]
    
    def _generate_queries(self, query: str) -> List[str]:
        variations = [
            query,
            f"什么是{query}？",
            f"解释一下{query}",
            f"{query}的含义是什么？"
        ]
        return variations
    
    def _deduplicate_and_rank(
        self,
        results: List[Dict[str, Any]]
    ) -> List[Dict[str, Any]]:
        doc_scores: Dict[str, Dict[str, Any]] = {}
        for result in results:
            doc_id = result['id']
            if doc_id not in doc_scores:
                doc_scores[doc_id] = {
                    'scores': [],
                    'text': result['text'],
                    'metadata': result['metadata']
                }
            doc_scores[doc_id]['scores'].append(result['score'])
        
        deduplicated: List[Dict[str, Any]] = []
        for doc_id, data in doc_scores.items():
            avg_score = sum(data['scores']) / len(data['scores'])
            deduplicated.append({
                'id': doc_id,
                'text': data['text'],
                'score': avg_score,
                'metadata': data['metadata']
            })
        
        return sorted(deduplicated, key=lambda x: x['score'], reverse=True)


class ContextAwareRetriever(BaseRetriever):
    def __init__(
        self,
        embedder: 'BaseEmbedder',
        vector_store: 'BaseVectorStore',
        context_window: int = 3
    ) -> None:
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.context_window = context_window
        self.context_history: List[str] = []
    
    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        **kwargs: Any
    ) -> List[Dict[str, Any]]:
        start_time = time.time()
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        context = kwargs.get('context', '')
        
        if not context and self.context_history:
            context = ' '.join(self.context_history[-self.context_window:])
        
        enhanced_query = self._enhance_query(query, context)
        
        query_embedding = self.embedder.embed(enhanced_query)
        results = self.vector_store.search(query_embedding, top_k)
        
        self.context_history.append(query)
        if len(self.context_history) > self.context_window * 2:
            self.context_history = self.context_history[-self.context_window * 2:]
        
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        self.last_retrieve_time = time.time() - start_time
        return results
    
    def clear_context(self) -> None:
        self.context_history.clear()
    
    def _enhance_query(self, query: str, context: str) -> str:
        if not context:
            return query
        return f"{context} 现在回答：{query}"


class RetrieverFactory:
    @staticmethod
    def get_retriever(retriever_type: str, **kwargs: Any) -> BaseRetriever:
        if retriever_type == 'vector':
            return VectorRetriever(**kwargs)
        elif retriever_type == 'hybrid':
            return HybridRetriever(**kwargs)
        elif retriever_type == 'multi-query':
            return MultiQueryRetriever(**kwargs)
        elif retriever_type == 'context-aware':
            return ContextAwareRetriever(**kwargs)
        elif retriever_type == 'bm25':
            from .bm25_retriever import BM25Retriever
            return BM25Retriever(**kwargs)
        elif retriever_type == 'bm25f':
            from .bm25f_retriever import BM25FRetriever
            return BM25FRetriever(**kwargs)
        elif retriever_type == 'tfidf':
            from .tfidf_retriever import TFIDFRetriever
            return TFIDFRetriever(**kwargs)
        elif retriever_type == 'fusion':
            from .fusion_retriever import FusionRetriever
            return FusionRetriever(**kwargs)
        elif retriever_type == 'reranking':
            from .reranking_retriever import RerankingRetriever
            return RerankingRetriever(**kwargs)
        elif retriever_type == 'parent':
            from .parent_retriever import ParentRetriever
            return ParentRetriever(**kwargs)
        elif retriever_type == 'hierarchical':
            from .hierarchical_retriever import HierarchicalRetriever
            return HierarchicalRetriever(**kwargs)
        elif retriever_type == 'ensemble':
            from .ensemble_retriever import EnsembleRetriever
            return EnsembleRetriever(**kwargs)
        elif retriever_type == 'time-decay':
            from .time_decay_retriever import TimeDecayRetriever
            return TimeDecayRetriever(**kwargs)
        elif retriever_type == 'keyword':
            from .keyword_retriever import KeywordRetriever
            return KeywordRetriever(**kwargs)
        elif retriever_type == 'similarity':
            from .similarity_retriever import SimilarityRetriever
            return SimilarityRetriever(**kwargs)
        elif retriever_type == 'mmr':
            from .mmr_retriever import MMRRetriever
            return MMRRetriever(**kwargs)
        elif retriever_type == 'colbert':
            from .colbert_retriever import ColBERTRetriever
            return ColBERTRetriever(**kwargs)
        elif retriever_type == 'dpr':
            from .dpr_retriever import DPRRetriever
            return DPRRetriever(**kwargs)
        elif retriever_type == 'cross-encoder':
            from .cross_encoder_retriever import CrossEncoderRetriever
            return CrossEncoderRetriever(**kwargs)
        elif retriever_type == 'embedding-reranker':
            from .embedding_reranker_retriever import EmbeddingRerankerRetriever
            return EmbeddingRerankerRetriever(**kwargs)
        elif retriever_type == 'semantic-chunk':
            from .semantic_chunk_retriever import SemanticChunkRetriever
            return SemanticChunkRetriever(**kwargs)
        elif retriever_type == 'adaptive':
            from .adaptive_retriever import AdaptiveRetriever
            return AdaptiveRetriever(**kwargs)
        elif retriever_type == 'diversity-aware':
            from .diversity_aware_retriever import DiversityAwareRetriever
            return DiversityAwareRetriever(**kwargs)
        elif retriever_type == 'entity-aware':
            from .entity_aware_retriever import EntityAwareRetriever
            return EntityAwareRetriever(**kwargs)
        else:
            raise ValueError(f"Unsupported retriever type: {retriever_type}")


def create_retriever(retriever_type: str, **kwargs: Any) -> BaseRetriever:
    return RetrieverFactory.get_retriever(retriever_type, **kwargs)
