#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
BM25F检索器实现 (字段级BM25)
支持多字段权重的检索技术
"""

from typing import List, Dict, Any
import math
from .retrievers import BaseRetriever

class BM25FRetriever(BaseRetriever):
    def __init__(self, k1: float = 1.2, b: float = 0.75, field_weights: Dict[str, float] = None):
        """
        初始化BM25F检索器
        
        Args:
            k1: BM25参数，控制词频饱和度
            b: BM25参数，控制文档长度归一化
            field_weights: 字段权重字典，如{'title': 2.0, 'content': 1.0}
        """
        super().__init__()
        self.k1 = k1
        self.b = b
        self.field_weights = field_weights or {'content': 1.0}
        self.documents = []
        self.doc_lengths = {}
        self.field_lengths = {}
        self.inverted_index = {}
        self.avg_doc_length = 0
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        添加文档到索引
        
        Args:
            documents: 文档列表，每个文档包含多个字段
                      例如: [{'title': '...', 'content': '...'}, ...]
        """
        self.documents.extend(documents)
        
        # 构建倒排索引
        for doc_id, doc in enumerate(self.documents):
            total_length = 0
            field_lengths = {}
            
            for field, weight in self.field_weights.items():
                if field in doc:
                    text = doc[field]
                    tokens = self._tokenize(text)
                    field_length = len(tokens)
                    field_lengths[field] = field_length
                    total_length += field_length
                    
                    # 更新倒排索引
                    for token in tokens:
                        if token not in self.inverted_index:
                            self.inverted_index[token] = {}
                        if doc_id not in self.inverted_index[token]:
                            self.inverted_index[token][doc_id] = {}
                        if field not in self.inverted_index[token][doc_id]:
                            self.inverted_index[token][doc_id][field] = 0
                        self.inverted_index[token][doc_id][field] += 1
            
            self.doc_lengths[doc_id] = total_length
            self.field_lengths[doc_id] = field_lengths
        
        # 计算平均文档长度
        if self.doc_lengths:
            self.avg_doc_length = sum(self.doc_lengths.values()) / len(self.doc_lengths)
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用BM25F算法检索文档
        
        Args:
            query: 查询文本
            top_k: 返回文档数量
            **kwargs: 额外参数
            
        Returns:
            检索结果列表
        """
        # 检查缓存
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            if cache_key in self._cache:
                return self._cache[cache_key]
        
        # 分词查询
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []
        
        # 计算每个文档的BM25F分数
        doc_scores = {}
        
        for doc_id in range(len(self.documents)):
            score = 0.0
            
            for token in query_tokens:
                if token in self.inverted_index:
                    # 计算IDF
                    df = len(self.inverted_index[token])
                    idf = math.log((len(self.documents) - df + 0.5) / (df + 0.5) + 1.0)
                    
                    # 计算字段级TF
                    if doc_id in self.inverted_index[token]:
                        field_tfs = self.inverted_index[token][doc_id]
                        token_score = 0.0
                        
                        for field, tf in field_tfs.items():
                            if field in self.field_weights:
                                weight = self.field_weights[field]
                                field_length = self.field_lengths.get(doc_id, {}).get(field, 0)
                                doc_length = self.doc_lengths.get(doc_id, 0)
                                
                                if doc_length > 0:
                                    # 计算字段级BM25分数
                                    field_score = self._calculate_field_score(tf, doc_length, field_length, idf)
                                    token_score += weight * field_score
                        
                        score += token_score
            
            if score > 0:
                doc_scores[doc_id] = score
        
        # 排序并返回结果
        sorted_docs = sorted(doc_scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        
        results = []
        for doc_id, score in sorted_docs:
            if doc_id < len(self.documents):
                result = {
                    'id': str(doc_id),
                    'score': score,
                    'metadata': self.documents[doc_id]
                }
                # 提取文本内容
                text_parts = []
                for field in self.field_weights:
                    if field in self.documents[doc_id]:
                        text_parts.append(self.documents[doc_id][field])
                result['text'] = ' '.join(text_parts)
                results.append(result)
        
        # 缓存结果
        if self.cache_enabled:
            cache_key = self._get_cache_key(query, top_k, **kwargs)
            self._cache[cache_key] = results
        
        return results
    
    def _calculate_field_score(self, tf: int, doc_length: int, field_length: int, idf: float) -> float:
        """
        计算字段级BM25分数
        
        Args:
            tf: 词频
            doc_length: 文档总长度
            field_length: 字段长度
            idf: 逆文档频率
            
        Returns:
            字段级分数
        """
        # 计算字段长度归一化
        field_norm = 1.0 - self.b + self.b * (field_length / max(self.avg_doc_length, 1))
        
        # 计算BM25分数
        numerator = tf * (self.k1 + 1)
        denominator = tf + self.k1 * field_norm
        
        return idf * (numerator / denominator)
    
    def _tokenize(self, text: str) -> List[str]:
        """
        简单的分词
        
        Args:
            text: 输入文本
            
        Returns:
            token列表
        """
        return text.lower().split()
    
    def clear_index(self):
        """
        清空索引
        """
        self.documents = []
        self.doc_lengths = {}
        self.field_lengths = {}
        self.inverted_index = {}
        self.avg_doc_length = 0
