"""
基于正则表达式的分块策略
"""

import time
import re
from typing import List, Generator, Optional
from .base_splitter import BaseSplitter

class RegexSplitter(BaseSplitter):
    """
    基于正则表达式的分块策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, pattern: str = r'[。！？.!?]'):
        """
        初始化正则表达式分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            pattern: 用于分割的正则表达式模式
        """
        super().__init__(chunk_size, chunk_overlap)
        self.pattern = pattern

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
        
        # 使用正则表达式分割文本
        parts = re.split(self.pattern, text)
        # 过滤空部分
        parts = [part.strip() for part in parts if part.strip()]
        
        if not parts:
            return []
        
        chunks = []
        current_chunk = []
        current_length = 0
        start_time = time.time()
        
        for part in parts:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            part_length = len(part)
            if current_length + part_length <= self.chunk_size:
                current_chunk.append(part)
                current_length += part_length
            else:
                # 完成当前chunk
                if self.pattern:
                    chunks.append(self.pattern.strip().join(current_chunk) + self.pattern.strip())
                else:
                    chunks.append(''.join(current_chunk))
                
                # 添加重叠部分
                overlap_size = 0
                overlap_chunk = []
                for i in range(len(current_chunk)-1, -1, -1):
                    overlap_size += len(current_chunk[i])
                    overlap_chunk.insert(0, current_chunk[i])
                    if overlap_size >= self.chunk_overlap:
                        break
                
                current_chunk = overlap_chunk
                current_length = overlap_size
                current_chunk.append(part)
                current_length += part_length
        
        # 处理最后一个chunk
        if current_chunk:
            if self.pattern:
                chunks.append(self.pattern.strip().join(current_chunk) + self.pattern.strip())
            else:
                chunks.append(''.join(current_chunk))
        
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
        
        # 使用正则表达式分割文本
        parts = re.split(self.pattern, text)
        # 过滤空部分
        parts = [part.strip() for part in parts if part.strip()]
        
        if not parts:
            return
        
        current_chunk = []
        current_length = 0
        start_time = time.time()
        
        for part in parts:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            part_length = len(part)
            if current_length + part_length <= self.chunk_size:
                current_chunk.append(part)
                current_length += part_length
            else:
                # 完成当前chunk
                if self.pattern:
                    yield self.pattern.strip().join(current_chunk) + self.pattern.strip()
                else:
                    yield ''.join(current_chunk)
                
                # 添加重叠部分
                overlap_size = 0
                overlap_chunk = []
                for i in range(len(current_chunk)-1, -1, -1):
                    overlap_size += len(current_chunk[i])
                    overlap_chunk.insert(0, current_chunk[i])
                    if overlap_size >= self.chunk_overlap:
                        break
                
                current_chunk = overlap_chunk
                current_length = overlap_size
                current_chunk.append(part)
                current_length += part_length
        
        # 处理最后一个chunk
        if current_chunk:
            if self.pattern:
                yield self.pattern.strip().join(current_chunk) + self.pattern.strip()
            else:
                yield ''.join(current_chunk)
