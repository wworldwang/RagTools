"""
基于内容感知的分块策略
"""

import time
import re
from typing import List, Generator, Dict, Any
from .base_splitter import BaseSplitter

class ContentAwareSplitter(BaseSplitter):
    """
    基于内容感知的分块策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        初始化内容感知分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
        """
        super().__init__(chunk_size, chunk_overlap)
        # 定义内容类型和对应的分割规则
        self.content_patterns = {
            'heading': r'^#{1,6}\s+.+',  # Markdown标题
            'list': r'^([*+-]|\d+\.)\s+.+',  # 列表项
            'quote': r'^>\s+.+',  # 引用
            'code': r'```[\s\S]*?```',  # 代码块
            'table': r'\|.+\|',  # 表格
        }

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
        current_chunk = []
        current_length = 0
        start_time = time.time()
        
        # 按行处理文本
        lines = text.split('\n')
        
        for line in lines:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            line_length = len(line)
            
            # 检查当前行是否是特殊内容类型
            content_type = self._detect_content_type(line)
            
            if content_type:
                # 如果是特殊内容类型，检查是否需要开始新的chunk
                if current_length + line_length > self.chunk_size:
                    # 完成当前chunk
                    chunks.append('\n'.join(current_chunk))
                    current_chunk = []
                    current_length = 0
                
                # 添加特殊内容
                current_chunk.append(line)
                current_length += line_length
            else:
                # 普通文本，按大小分割
                if current_length + line_length <= self.chunk_size:
                    current_chunk.append(line)
                    current_length += line_length
                else:
                    # 完成当前chunk
                    chunks.append('\n'.join(current_chunk))
                    
                    # 添加重叠部分
                    overlap_size = 0
                    overlap_lines = []
                    for i in range(len(current_chunk)-1, -1, -1):
                        overlap_size += len(current_chunk[i])
                        overlap_lines.insert(0, current_chunk[i])
                        if overlap_size >= self.chunk_overlap:
                            break
                    
                    current_chunk = overlap_lines
                    current_length = overlap_size
                    current_chunk.append(line)
                    current_length += line_length
        
        # 处理最后一个chunk
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        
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
        
        current_chunk = []
        current_length = 0
        start_time = time.time()
        
        # 按行处理文本
        lines = text.split('\n')
        
        for line in lines:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            line_length = len(line)
            
            # 检查当前行是否是特殊内容类型
            content_type = self._detect_content_type(line)
            
            if content_type:
                # 如果是特殊内容类型，检查是否需要开始新的chunk
                if current_length + line_length > self.chunk_size:
                    # 完成当前chunk
                    yield '\n'.join(current_chunk)
                    current_chunk = []
                    current_length = 0
                
                # 添加特殊内容
                current_chunk.append(line)
                current_length += line_length
            else:
                # 普通文本，按大小分割
                if current_length + line_length <= self.chunk_size:
                    current_chunk.append(line)
                    current_length += line_length
                else:
                    # 完成当前chunk
                    yield '\n'.join(current_chunk)
                    
                    # 添加重叠部分
                    overlap_size = 0
                    overlap_lines = []
                    for i in range(len(current_chunk)-1, -1, -1):
                        overlap_size += len(current_chunk[i])
                        overlap_lines.insert(0, current_chunk[i])
                        if overlap_size >= self.chunk_overlap:
                            break
                    
                    current_chunk = overlap_lines
                    current_length = overlap_size
                    current_chunk.append(line)
                    current_length += line_length
        
        # 处理最后一个chunk
        if current_chunk:
            yield '\n'.join(current_chunk)
    
    def _detect_content_type(self, line: str) -> str:
        """
        检测文本行的内容类型
        
        Args:
            line: 文本行
            
        Returns:
            内容类型或空字符串
        """
        for content_type, pattern in self.content_patterns.items():
            if re.match(pattern, line):
                return content_type
        return ''
