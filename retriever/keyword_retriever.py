"""
关键词检索器
"""

import time
import re
from typing import List, Dict, Any
from .retrievers import BaseRetriever

class KeywordRetriever(BaseRetriever):
    """
    关键词检索器，基于关键词匹配进行检索
    """
    def __init__(self, documents: List[Dict[str, Any]] = None, 
                 match_type: str = 'exact', case_sensitive: bool = False):
        """
        初始化关键词检索器
        
        Args:
            documents: 文档列表
            match_type: 匹配类型（exact: 精确匹配, partial: 部分匹配, regex: 正则表达式）
            case_sensitive: 是否区分大小写
        """
        self.documents = documents or []
        self.match_type = match_type
        self.case_sensitive = case_sensitive
    
    def add_documents(self, documents: List[Dict[str, Any]]):
        """
        添加文档
        
        Args:
            documents: 文档列表
        """
        self.documents.extend(documents)
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        使用关键词匹配检索文档
        
        Args:
            query: 查询文本
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表
        """
        start_time = time.time()
        
        if not self.documents:
            return []
        
        # 提取查询关键词
        keywords = self._extract_keywords(query)
        
        # 计算每个文档的匹配分数
        scored_docs = []
        for doc in self.documents:
            score = self._calculate_match_score(doc['text'], keywords)
            if score > 0:
                scored_docs.append({
                    'id': doc['id'],
                    'text': doc['text'],
                    'score': score,
                    'metadata': doc['metadata']
                })
        
        # 排序并返回top_k
        sorted_docs = sorted(scored_docs, key=lambda x: x['score'], reverse=True)
        
        end_time = time.time()
        self.last_retrieve_time = end_time - start_time
        
        return sorted_docs[:top_k]
    
    def _extract_keywords(self, query: str) -> List[str]:
        """
        提取查询关键词
        
        Args:
            query: 查询文本
            
        Returns:
            关键词列表
        """
        # 简单的分词
        keywords = query.split()
        
        # 去除停用词
        stop_words = {'的', '了', '是', '在', '和', '有', '我', '你', '他', '她', '它', 
                   'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been', 
                   'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 
                   'would', 'could', 'should', 'may', 'might', 'must', 'shall'}
        
        keywords = [kw for kw in keywords if kw.lower() not in stop_words]
        
        return keywords
    
    def _calculate_match_score(self, text: str, keywords: List[str]) -> float:
        """
        计算匹配分数
        
        Args:
            text: 文档文本
            keywords: 关键词列表
            
        Returns:
            匹配分数
        """
        if not keywords:
            return 0.0
        
        # 根据大小写敏感度处理文本
        search_text = text if self.case_sensitive else text.lower()
        search_keywords = keywords if self.case_sensitive else [kw.lower() for kw in keywords]
        
        total_score = 0.0
        
        for keyword in search_keywords:
            if self.match_type == 'exact':
                # 精确匹配
                if keyword in search_text:
                    total_score += 1.0
            elif self.match_type == 'partial':
                # 部分匹配
                if keyword in search_text:
                    total_score += 0.5
            elif self.match_type == 'regex':
                # 正则表达式匹配
                try:
                    pattern = re.compile(keyword, re.IGNORECASE if not self.case_sensitive else 0)
                    if pattern.search(search_text):
                        total_score += 1.0
                except re.error:
                    pass
        
        # 归一化分数
        normalized_score = total_score / len(keywords) if keywords else 0.0
        
        return normalized_score
    
    def batch_retrieve(self, queries: List[str], top_k: int = 5) -> List[List[Dict[str, Any]]]:
        """
        批量检索
        
        Args:
            queries: 查询列表
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表的列表
        """
        results = []
        for query in queries:
            result = self.retrieve(query, top_k)
            results.append(result)
        return results
