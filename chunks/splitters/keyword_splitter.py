"""
基于关键词的分块策略
"""

import time
import re
from typing import List, Generator, Set, Optional
from .base_splitter import BaseSplitter

class KeywordSplitter(BaseSplitter):
    """
    基于关键词的分块策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, keywords: Set[str] = None, 
                 case_sensitive: bool = False, context_size: int = 100):
        """
        初始化关键词分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            keywords: 关键词集合
            case_sensitive: 是否区分大小写
            context_size: 关键词上下文大小
        """
        super().__init__(chunk_size, chunk_overlap)
        self.keywords = keywords or set()
        self.case_sensitive = case_sensitive
        self.context_size = context_size

    def split(self, text: str) -> List[str]:
        """
        分割文本
        
        Args:
            text: 要分割的文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        # 如果没有关键词，使用固定大小分割
        if not self.keywords:
            from .fixed_size_splitter import FixedSizeSplitter
            splitter = FixedSizeSplitter(self.chunk_size, self.chunk_overlap)
            return splitter.split(text)
        
        # 查找所有关键词位置
        keyword_positions = self._find_keyword_positions(text)
        if not keyword_positions:
            # 如果没有找到关键词，使用固定大小分割
            from .fixed_size_splitter import FixedSizeSplitter
            splitter = FixedSizeSplitter(self.chunk_size, self.chunk_overlap)
            return splitter.split(text)
        
        # 根据关键词位置分割文本
        chunks = []
        current_pos = 0
        text_length = len(text)
        start_time = time.time()
        
        for keyword_pos in keyword_positions:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            # 计算当前chunk的起始和结束位置
            chunk_start = max(0, keyword_pos - self.context_size)
            chunk_end = min(text_length, keyword_pos + self.context_size)
            
            # 如果当前chunk与上一个chunk重叠过多，跳过
            if chunk_start < current_pos:
                continue
            
            # 提取chunk
            chunk = text[chunk_start:chunk_end]
            
            # 如果chunk太小，跳过
            if len(chunk) < self.chunk_size // 4:
                continue
            
            chunks.append(chunk)
            current_pos = chunk_end - self.chunk_overlap
            
            if current_pos >= text_length:
                break
        
        # 处理剩余的文本
        if current_pos < text_length:
            remaining_text = text[current_pos:]
            if remaining_text.strip():
                chunks.append(remaining_text)
        
        return chunks
    
    def split_streaming(self, text: str) -> Generator[str, None, None]:
        """
        流式分割文本
        
        Args:
            text: 要分割的文本
            
        Yields:
            分割后的文本块
        """
        for chunk in self.split(text):
            yield chunk
    
    def _find_keyword_positions(self, text: str) -> List[int]:
        """
        查找所有关键词在文本中的位置
        
        Args:
            text: 要搜索的文本
            
        Returns:
            关键词位置列表
        """
        positions = []
        
        for keyword in self.keywords:
            # 根据大小写敏感性处理文本
            search_text = text if self.case_sensitive else text.lower()
            search_keyword = keyword if self.case_sensitive else keyword.lower()
            
            # 查找关键词的所有出现位置
            start_pos = 0
            while True:
                pos = search_text.find(search_keyword, start_pos)
                if pos == -1:
                    break
                positions.append(pos)
                start_pos = pos + len(search_keyword)
        
        # 按位置排序
        positions.sort()
        
        return positions
    
    def add_keyword(self, keyword: str) -> None:
        """
        添加关键词
        
        Args:
            keyword: 要添加的关键词
        """
        self.keywords.add(keyword)
    
    def remove_keyword(self, keyword: str) -> None:
        """
        移除关键词
        
        Args:
            keyword: 要移除的关键词
        """
        if keyword in self.keywords:
            self.keywords.remove(keyword)
    
    def set_keywords(self, keywords: Set[str]) -> None:
        """
        设置关键词集合
        
        Args:
            keywords: 关键词集合
        """
        self.keywords = keywords.copy()
    
    def clear_keywords(self) -> None:
        """
        清空关键词集合
        """
        self.keywords.clear()
