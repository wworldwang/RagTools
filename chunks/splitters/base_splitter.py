"""
基础分块策略
"""

import time
from abc import ABC, abstractmethod
from typing import List, Generator, Optional

# 默认配置
DEFAULT_CHUNK_SIZE = 1000  # 默认 chunk 大小
DEFAULT_CHUNK_OVERLAP = 200  # 默认重叠大小
DEFAULT_TIMEOUT = 300  # 默认超时时间（秒）
DEFAULT_MEMORY_LIMIT = 512 * 1024 * 1024  # 默认内存限制（512MB）

class BaseSplitter(ABC):
    """
    基础分割器抽象类
    """
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        """
        初始化分割器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.timeout = DEFAULT_TIMEOUT
        self.memory_limit = DEFAULT_MEMORY_LIMIT
    
    @abstractmethod
    def split(self, text: str) -> List[str]:
        """
        分割文本
        
        Args:
            text: 要分割的文本
            
        Returns:
            分割后的文本块列表
        """
        pass
    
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
    
    def _check_memory_usage(self) -> int:
        """
        检查当前内存使用情况
        
        Returns:
            当前内存使用量（字节）
        """
        try:
            import psutil
            return psutil.Process().memory_info().rss
        except ImportError:
            # 如果没有psutil，返回一个默认值
            return 0
    
    def _check_timeout(self, start_time: float) -> None:
        """
        检查是否超时
        
        Args:
            start_time: 开始时间
            
        Raises:
            TimeoutError: 如果超时
        """
        if time.time() - start_time > self.timeout:
            raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
    
    def _check_memory(self) -> None:
        """
        检查内存使用
        
        Raises:
            MemoryError: 如果内存使用超过限制
        """
        if self._check_memory_usage() > self.memory_limit:
            raise MemoryError(f"Memory limit exceeded while splitting text")
