"""
日志分块策略
"""

import time
import re
from typing import List, Generator, Dict, Any, Optional
from datetime import datetime
from .base_splitter import BaseSplitter

class LogSplitter(BaseSplitter):
    """
    日志分块策略，专门用于处理日志文件
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, 
                 preserve_log_entries: bool = True, time_window: Optional[int] = None):
        """
        初始化日志分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            preserve_log_entries: 是否保持日志条目的完整性
            time_window: 时间窗口（秒），用于按时间分组日志
        """
        super().__init__(chunk_size, chunk_overlap)
        self.preserve_log_entries = preserve_log_entries
        self.time_window = time_window
        # 日志格式模式
        self.log_patterns = {
            'timestamp': [
                r'\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}',  # ISO格式
                r'\d{2}/\d{2}/\d{4}\s\d{2}:\d{2}:\d{2}',  # 美国格式
                r'\d{2}\.\d{2}\.\d{4}\s\d{2}:\d{2}:\d{2}',  # 欧洲格式
                r'\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}',  # syslog格式
                r'\d{10,13}',  # Unix时间戳
            ],
            'level': [
                r'\b(DEBUG|INFO|WARN|WARNING|ERROR|FATAL|CRITICAL|TRACE)\b',
                r'\b(debug|info|warn|warning|error|fatal|critical|trace)\b'
            ],
            'log_entry': [
                r'^\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}',  # ISO格式
                r'^\d{2}/\d{2}/\d{4}\s\d{2}:\d{2}:\d{2}',  # 美国格式
                r'^\d{2}\.\d{2}\.\d{4}\s\d{2}:\d{2}:\d{2}',  # 欧洲格式
                r'^\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}',  # syslog格式
                r'^\d{10,13}',  # Unix时间戳
            ]
        }
    
    def split(self, text: str) -> List[str]:
        """
        分割日志文本
        
        Args:
            text: 要分割的日志文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        start_time = time.time()
        
        # 解析日志条目
        log_entries = self._parse_log_entries(text)
        
        if not log_entries:
            # 如果没有找到日志条目，使用默认的分块策略
            from ..chunkers import SentenceSplitter
            splitter = SentenceSplitter(self.chunk_size, self.chunk_overlap)
            return splitter.split(text)
        
        # 按时间窗口分组
        if self.time_window:
            log_entries = self._group_by_time_window(log_entries)
        
        # 分割日志条目
        chunks = []
        current_chunk = []
        current_size = 0
        
        for entry in log_entries:
            entry_size = len(entry)
            
            if self.preserve_log_entries:
                # 保持日志条目完整性
                if current_size + entry_size > self.chunk_size and current_chunk:
                    chunks.append('\n'.join(current_chunk))
                    current_chunk = []
                    current_size = 0
                
                current_chunk.append(entry)
                current_size += entry_size
            else:
                # 可以分割日志条目
                if current_size + entry_size > self.chunk_size and current_chunk:
                    chunks.append('\n'.join(current_chunk))
                    current_chunk = []
                    current_size = 0
                
                current_chunk.append(entry)
                current_size += entry_size
        
        # 添加最后一个块
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        
        end_time = time.time()
        self.last_split_time = end_time - start_time
        
        return chunks
    
    def split_streaming(self, text: str) -> Generator[str, None, None]:
        """
        流式分割日志文本
        
        Args:
            text: 要分割的日志文本
            
        Yields:
            分割后的文本块
        """
        for chunk in self.split(text):
            yield chunk
    
    def _parse_log_entries(self, text: str) -> List[str]:
        """
        解析日志条目
        
        Args:
            text: 日志文本
            
        Returns:
            日志条目列表
        """
        log_entries = []
        lines = text.split('\n')
        
        current_entry = ""
        
        for line in lines:
            # 检查是否是新的日志条目
            if self._is_log_entry(line):
                # 保存当前条目
                if current_entry.strip():
                    log_entries.append(current_entry.strip())
                
                # 开始新条目
                current_entry = line
            else:
                # 继续当前条目
                current_entry += "\n" + line
        
        # 添加最后一个条目
        if current_entry.strip():
            log_entries.append(current_entry.strip())
        
        return log_entries
    
    def _is_log_entry(self, line: str) -> bool:
        """
        判断是否是日志条目
        
        Args:
            line: 文本行
            
        Returns:
            是否是日志条目
        """
        for pattern in self.log_patterns['log_entry']:
            if re.match(pattern, line.strip()):
                return True
        return False
    
    def _group_by_time_window(self, log_entries: List[str]) -> List[str]:
        """
        按时间窗口分组日志条目
        
        Args:
            log_entries: 日志条目列表
            
        Returns:
            分组后的日志条目列表
        """
        grouped_entries = []
        current_group = []
        last_timestamp = None
        
        for entry in log_entries:
            timestamp = self._extract_timestamp(entry)
            
            if timestamp:
                if last_timestamp:
                    time_diff = (timestamp - last_timestamp).total_seconds()
                    
                    if time_diff > self.time_window:
                        # 开始新的分组
                        if current_group:
                            grouped_entries.append('\n'.join(current_group))
                            current_group = []
                
                last_timestamp = timestamp
            
            current_group.append(entry)
        
        # 添加最后一个分组
        if current_group:
            grouped_entries.append('\n'.join(current_group))
        
        return grouped_entries
    
    def _extract_timestamp(self, log_entry: str) -> Optional[datetime]:
        """
        提取日志条目的时间戳
        
        Args:
            log_entry: 日志条目
            
        Returns:
            时间戳对象
        """
        for pattern in self.log_patterns['timestamp']:
            match = re.search(pattern, log_entry)
            if match:
                try:
                    timestamp_str = match.group()
                    # 尝试解析时间戳
                    if re.match(r'^\d{10,13}$', timestamp_str):
                        # Unix时间戳
                        timestamp = int(timestamp_str)
                        if timestamp > 1e12:
                            timestamp = timestamp / 1000
                        return datetime.fromtimestamp(timestamp)
                    else:
                        # 其他格式的时间戳
                        timestamp_str = timestamp_str.replace('T', ' ')
                        return datetime.strptime(timestamp_str.split('.')[0], '%Y-%m-%d %H:%M:%S')
                except:
                    continue
        
        return None
