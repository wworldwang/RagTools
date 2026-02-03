"""
基于自定义边界的分块策略
"""

import time
from typing import List, Generator, Optional, Set
from .base_splitter import BaseSplitter

class CustomBoundarySplitter(BaseSplitter):
    """
    基于自定义边界的分块策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, boundaries: Set[str] = None):
        """
        初始化自定义边界分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            boundaries: 自定义边界集合
        """
        super().__init__(chunk_size, chunk_overlap)
        self.boundaries = boundaries or {'。', '！', '？', '.', '!', '?', '\n', '\n\n'}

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
        current_pos = 0
        text_length = len(text)
        start_time = time.time()
        
        while current_pos < text_length:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            # 计算当前chunk的结束位置
            end_pos = current_pos + self.chunk_size
            if end_pos >= text_length:
                # 处理最后一个chunk
                chunks.append(text[current_pos:])
                break
            
            # 尝试在自定义边界处分割
            best_split_pos = end_pos
            for i in range(end_pos, current_pos, -1):
                if i < text_length and text[i] in self.boundaries:
                    best_split_pos = i + 1
                    break
            
            # 如果找到了合适的分割位置
            if best_split_pos != end_pos:
                chunks.append(text[current_pos:best_split_pos])
                current_pos = best_split_pos - self.chunk_overlap
            else:
                # 否则按字符分割
                chunks.append(text[current_pos:end_pos])
                current_pos = end_pos - self.chunk_overlap
            
            if current_pos < 0:
                current_pos = 0
            if current_pos >= text_length:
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
        
        current_pos = 0
        text_length = len(text)
        start_time = time.time()
        
        while current_pos < text_length:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            # 计算当前chunk的结束位置
            end_pos = current_pos + self.chunk_size
            if end_pos >= text_length:
                # 处理最后一个chunk
                yield text[current_pos:]
                break
            
            # 尝试在自定义边界处分割
            best_split_pos = end_pos
            for i in range(end_pos, current_pos, -1):
                if i < text_length and text[i] in self.boundaries:
                    best_split_pos = i + 1
                    break
            
            # 如果找到了合适的分割位置
            if best_split_pos != end_pos:
                yield text[current_pos:best_split_pos]
                current_pos = best_split_pos - self.chunk_overlap
            else:
                # 否则按字符分割
                yield text[current_pos:end_pos]
                current_pos = end_pos - self.chunk_overlap
            
            if current_pos < 0:
                current_pos = 0
            if current_pos >= text_length:
                break
