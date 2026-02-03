"""
时间衰减检索器
"""

import time
from typing import List, Dict, Any
from .retrievers import BaseRetriever

class TimeDecayRetriever(BaseRetriever):
    """
    时间衰减检索器，根据文档时间进行衰减
    """
    def __init__(self, base_retriever: BaseRetriever, decay_rate: float = 0.1, 
                 time_unit: str = 'days', current_time: float = None):
        """
        初始化时间衰减检索器
        
        Args:
            base_retriever: 基础检索器
            decay_rate: 衰减率
            time_unit: 时间单位（seconds, minutes, hours, days）
            current_time: 当前时间戳
        """
        self.base_retriever = base_retriever
        self.decay_rate = decay_rate
        self.time_unit = time_unit
        self.current_time = current_time or time.time()
        
        # 时间单位转换因子
        self.time_factors = {
            'seconds': 1,
            'minutes': 60,
            'hours': 3600,
            'days': 86400
        }
    
    def retrieve(self, query: str, top_k: int = 5, **kwargs) -> List[Dict[str, Any]]:
        """
        检索并应用时间衰减
        
        Args:
            query: 查询文本
            top_k: 返回的文档数量
            
        Returns:
            检索结果列表
        """
        start_time = time.time()
        
        # 先检索
        initial_results = self.base_retriever.retrieve(query, top_k * 2, **kwargs)
        
        if not initial_results:
            return []
        
        # 应用时间衰减
        decayed_results = self._apply_time_decay(initial_results)
        
        # 排序并返回top_k
        sorted_results = sorted(decayed_results, key=lambda x: x['score'], reverse=True)
        
        end_time = time.time()
        self.last_retrieve_time = end_time - start_time
        
        return sorted_results[:top_k]
    
    def _apply_time_decay(self, results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        应用时间衰减
        
        Args:
            results: 原始结果
            
        Returns:
            衰减后的结果
        """
        decayed_results = []
        time_factor = self.time_factors.get(self.time_unit, 86400)
        
        for result in results:
            # 获取文档时间
            doc_time = result.get('metadata', {}).get('timestamp', self.current_time)
            
            # 计算时间差
            time_diff = (self.current_time - doc_time) / time_factor
            
            # 计算衰减因子
            decay_factor = self._calculate_decay_factor(time_diff)
            
            # 应用衰减
            decayed_result = result.copy()
            decayed_result['score'] = result['score'] * decay_factor
            decayed_result['time_diff'] = time_diff
            decayed_result['decay_factor'] = decay_factor
            
            decayed_results.append(decayed_result)
        
        return decayed_results
    
    def _calculate_decay_factor(self, time_diff: float) -> float:
        """
        计算衰减因子
        
        Args:
            time_diff: 时间差
            
        Returns:
            衰减因子
        """
        # 指数衰减
        return 1.0 / (1.0 + self.decay_rate * time_diff)
    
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
