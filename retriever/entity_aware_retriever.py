from abc import ABC
from typing import List, Dict, Any
from .retrievers import BaseRetriever
from embedding import BaseEmbedder
from vector import BaseVectorStore
import numpy as np
import time

# 尝试导入spacy
try:
    import spacy
    SPACY_AVAILABLE = True
except ImportError:
    SPACY_AVAILABLE = False
    spacy = None

class EntityAwareRetriever(BaseRetriever, ABC):
    """
    实体感知检索器
    
    基于文档中的实体进行增强检索，通过识别和利用查询和文档中的实体信息来提高检索准确性。
    """
    
    def __init__(self, embedder: BaseEmbedder, vector_store: BaseVectorStore, entity_weight: float = 0.3, spacy_model: str = "zh_core_web_sm"):
        """
        初始化实体感知检索器
        
        Args:
            embedder: 嵌入模型
            vector_store: 向量存储
            entity_weight: 实体权重，范围0-1
            spacy_model: spaCy模型名称，用于实体识别
        """
        super().__init__()
        self.embedder = embedder
        self.vector_store = vector_store
        self.entity_weight = entity_weight
        self.spacy_model = spacy_model
        
        # 加载spaCy模型
        self.nlp = None
        if SPACY_AVAILABLE:
            try:
                self.nlp = spacy.load(spacy_model)
            except Exception as e:
                print(f"警告: 无法加载spaCy模型 {spacy_model}，将使用简化的实体识别: {e}")
                self.nlp = None
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        检索相关文档
        
        Args:
            query: 查询文本
            top_k: 返回的文档数量
            **kwargs: 其他参数
            
        Returns:
            检索结果列表
        """
        start_time = time.time()
        
        # 检查缓存
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        # 提取查询中的实体
        query_entities = self._extract_entities(query)
        
        # 基本向量检索
        query_embedding = self.embedder.embed(query)
        vector_results = self.vector_store.search(query_embedding, top_k * 2)
        
        # 实体增强排序
        enhanced_results = self._enhance_with_entities(query, query_entities, vector_results)
        
        # 缓存结果
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = enhanced_results
        
        self.last_retrieve_time = time.time() - start_time
        return enhanced_results[:top_k]
    
    def _extract_entities(self, text: str) -> List[str]:
        """
        提取文本中的实体
        
        Args:
            text: 输入文本
            
        Returns:
            实体列表
        """
        if not self.nlp:
            # 简化的实体识别（基于大写字母和专有名词）
            words = text.split()
            entities = [word for word in words if word.istitle() or len(word) > 2]
            return entities
        
        doc = self.nlp(text)
        entities = [ent.text for ent in doc.ents]
        return entities
    
    def _enhance_with_entities(self, query: str, query_entities: List[str], vector_results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        使用实体信息增强检索结果
        
        Args:
            query: 查询文本
            query_entities: 查询中的实体
            vector_results: 向量检索结果
            
        Returns:
            增强后的检索结果
        """
        if not query_entities:
            return vector_results
        
        enhanced_results = []
        for result in vector_results:
            # 提取文档中的实体
            doc_entities = self._extract_entities(result['text'])
            
            # 计算实体匹配分数
            entity_score = self._calculate_entity_score(query_entities, doc_entities)
            
            # 计算混合分数
            vector_score = result['score']
            hybrid_score = (1 - self.entity_weight) * vector_score + self.entity_weight * entity_score
            
            enhanced_results.append({
                'id': result['id'],
                'text': result['text'],
                'score': hybrid_score,
                'metadata': result['metadata'],
                'entity_score': entity_score,
                'vector_score': vector_score
            })
        
        # 按混合分数排序
        enhanced_results.sort(key=lambda x: x['score'], reverse=True)
        return enhanced_results
    
    def _calculate_entity_score(self, query_entities: List[str], doc_entities: List[str]) -> float:
        """
        计算实体匹配分数
        
        Args:
            query_entities: 查询中的实体
            doc_entities: 文档中的实体
            
        Returns:
            实体匹配分数
        """
        if not query_entities:
            return 0.0
        
        # 计算实体匹配数量
        matched_entities = set()
        for q_ent in query_entities:
            for d_ent in doc_entities:
                if q_ent.lower() in d_ent.lower() or d_ent.lower() in q_ent.lower():
                    matched_entities.add(q_ent)
                    break
        
        # 计算匹配分数
        score = len(matched_entities) / len(query_entities)
        return score