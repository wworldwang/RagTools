"""
层次化的分块策略
"""

import time
from typing import List, Generator, Dict, Any
from .base_splitter import BaseSplitter

class HierarchicalSplitter(BaseSplitter):
    """
    层次化的分块策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, levels: List[Dict[str, Any]] = None):
        """
        初始化层次化分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            levels: 层次化分割配置
        """
        super().__init__(chunk_size, chunk_overlap)
        # 定义默认层次结构
        self.levels = levels or [
            {'name': 'section', 'pattern': '\\n\\s*\\n', 'min_size': 500},
            {'name': 'paragraph', 'pattern': '\\n', 'min_size': 200},
            {'name': 'sentence', 'pattern': '[。！？.!?]', 'min_size': 50},
            {'name': 'phrase', 'pattern': '[，,；;]', 'min_size': 20},
            {'name': 'word', 'pattern': ' ', 'min_size': 5},
            {'name': 'character', 'pattern': '', 'min_size': 1}
        ]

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
        start_time = time.time()
        
        # 首先尝试最高层次的分割
        for level in self.levels:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            pattern = level['pattern']
            min_size = level['min_size']
            
            if pattern:
                import re
                parts = re.split(pattern, text)
                # 过滤空部分
                parts = [part.strip() for part in parts if part.strip()]
                
                if len(parts) > 1:
                    # 尝试用当前层次分割
                    chunks = self._split_with_level(parts, level, start_time)
                    if chunks:
                        return chunks
            else:
                # 最后一层，按字符分割
                return self._split_by_character(text, start_time)
        
        # 如果所有层次都失败，返回原始文本
        return [text]
    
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
    
    def _split_with_level(self, parts: List[str], level: Dict[str, Any], start_time: float) -> List[str]:
        """
        使用指定层次分割文本
        
        Args:
            parts: 文本部分列表
            level: 层次配置
            start_time: 开始时间
            
        Returns:
            分割后的文本块列表
        """
        chunks = []
        current_chunk = []
        current_length = 0
        pattern = level['pattern']
        
        for part in parts:
            # 检查超时
            self._check_timeout(start_time)
            
            part_length = len(part)
            if current_length + part_length <= self.chunk_size:
                current_chunk.append(part)
                current_length += part_length
            else:
                # 完成当前chunk
                if pattern:
                    chunks.append(pattern.strip().join(current_chunk) + pattern.strip())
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
            if pattern:
                chunks.append(pattern.strip().join(current_chunk) + pattern.strip())
            else:
                chunks.append(''.join(current_chunk))
        
        return chunks
    
    def _split_by_character(self, text: str, start_time: float) -> List[str]:
        """
        按字符分割文本
        
        Args:
            text: 要分割的文本
            start_time: 开始时间
            
        Returns:
            分割后的文本块列表
        """
        chunks = []
        start = 0
        text_length = len(text)
        
        while start < text_length:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            end = start + self.chunk_size
            if end >= text_length:
                chunks.append(text[start:])
                break
            
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
            
            if start < 0:
                start = 0
            if start >= text_length:
                break
        
        return chunks
