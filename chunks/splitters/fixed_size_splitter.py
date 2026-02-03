"""
固定大小的分块策略
"""

import time
from typing import List, Generator
from .base_splitter import BaseSplitter

class FixedSizeSplitter(BaseSplitter):
    """
    固定大小的分块策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        初始化固定大小分块器
        
        Args:
            chunk_size: 每个chunk的固定大小
            chunk_overlap: chunk之间的重叠大小
        """
        super().__init__(chunk_size, chunk_overlap)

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
        
        chunks = []
        start = 0
        text_length = len(text)
        start_time = time.time()
        
        while start < text_length:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            # 计算当前chunk的结束位置
            end = start + self.chunk_size
            if end >= text_length:
                # 处理最后一个chunk
                chunks.append(text[start:])
                break
            
            # 按固定大小分割
            chunks.append(text[start:end])
            
            # 更新起始位置，考虑重叠
            start = end - self.chunk_overlap
            
            if start < 0:
                start = 0
            if start >= text_length:
                break
        
        return chunks
    
    def split_streaming(self, text: str) -> Generator[str, None, None]:
        """
        流式分割文本
        
        Args:
            text: 要分割的文本
            
        Yields:
            分割后的文本块
        """
        if not text:
            return
        
        start = 0
        text_length = len(text)
        start_time = time.time()
        
        while start < text_length:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            # 计算当前chunk的结束位置
            end = start + self.chunk_size
            if end >= text_length:
                # 处理最后一个chunk
                yield text[start:]
                break
            
            # 按固定大小分割
            yield text[start:end]
            
            # 更新起始位置，考虑重叠
            start = end - self.chunk_overlap
            
            if start < 0:
                start = 0
            if start >= text_length:
                break
