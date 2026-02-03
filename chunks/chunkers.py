import re
import time
import gc
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Generator, Optional
from functools import lru_cache

# 导入新的分块策略
from .splitters import (
    TokenSplitter,
    HierarchicalSplitter,
    ContentAwareSplitter,
    RegexSplitter,
    CustomBoundarySplitter,
    FixedSizeSplitter,
    MarkdownSplitter,
    HTMLSplitter,
    CodeSplitter,
    SmartSplitter,
    KeywordSplitter,
    TableSplitter,
    QuestionAnswerSplitter,
    LogSplitter,
    XMLSplitter,
    JSONSplitter
)

# 缓存配置
SPLITTER_CACHE_SIZE = 100  # 缓存大小
SPLITTER_CACHE_TTL = 3600  # 缓存过期时间（秒）

# 默认配置
DEFAULT_CHUNK_SIZE = 1000  # 默认 chunk 大小
DEFAULT_CHUNK_OVERLAP = 200  # 默认重叠大小
DEFAULT_TIMEOUT = 300  # 默认超时时间（秒）
DEFAULT_MEMORY_LIMIT = 512 * 1024 * 1024  # 默认内存限制（512MB）

# 简单的缓存实现
class SplitterCache:
    """
    分割器缓存类
    """
    def __init__(self, max_size=SPLITTER_CACHE_SIZE, ttl=SPLITTER_CACHE_TTL):
        """
        初始化缓存
        
        Args:
            max_size: 缓存最大大小
            ttl: 缓存过期时间（秒）
        """
        self.cache = {}
        self.max_size = max_size
        self.ttl = ttl
    
    def get(self, key: str) -> Optional[List[str]]:
        """
        获取缓存
        
        Args:
            key: 缓存键
            
        Returns:
            缓存值或None
        """
        if key in self.cache:
            value, timestamp = self.cache[key]
            if time.time() - timestamp < self.ttl:
                return value
            else:
                del self.cache[key]
        return None
    
    def set(self, key: str, value: List[str]) -> None:
        """
        设置缓存
        
        Args:
            key: 缓存键
            value: 缓存值
        """
        if len(self.cache) >= self.max_size:
            # 移除最旧的缓存
            oldest_key = next(iter(self.cache))
            del self.cache[oldest_key]
        self.cache[key] = (value, time.time())
    
    def clear(self) -> None:
        """
        清空缓存
        """
        self.cache.clear()

# 创建全局缓存实例
splitter_cache = SplitterCache()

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

class FixedLengthSplitter(BaseSplitter):
    """
    固定长度分割器
    """
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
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
            if time.time() - start_time > self.timeout:
                raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
            
            # 检查内存使用
            if self._check_memory_usage() > self.memory_limit:
                raise MemoryError(f"Memory limit exceeded while splitting text")
            
            end = start + self.chunk_size
            if end >= text_length:
                chunks.append(text[start:])
                break
            
            # 尝试在句子边界处分割
            sentence_end = text.rfind('。', start, end)
            if sentence_end == -1:
                sentence_end = text.rfind('.', start, end)
            if sentence_end == -1:
                sentence_end = text.rfind('!', start, end)
            if sentence_end == -1:
                sentence_end = text.rfind('?', start, end)
            if sentence_end == -1:
                sentence_end = text.rfind('！', start, end)
            if sentence_end == -1:
                sentence_end = text.rfind('？', start, end)
            if sentence_end == -1:
                sentence_end = end
            else:
                sentence_end += 1
            
            chunks.append(text[start:sentence_end])
            start = sentence_end - self.chunk_overlap
            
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
            if time.time() - start_time > self.timeout:
                raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
            
            # 检查内存使用
            if self._check_memory_usage() > self.memory_limit:
                raise MemoryError(f"Memory limit exceeded while splitting text")
            
            end = start + self.chunk_size
            if end >= text_length:
                yield text[start:]
                break
            
            # 尝试在句子边界处分割
            sentence_end = text.rfind('。', start, end)
            if sentence_end == -1:
                sentence_end = text.rfind('.', start, end)
            if sentence_end == -1:
                sentence_end = text.rfind('!', start, end)
            if sentence_end == -1:
                sentence_end = text.rfind('?', start, end)
            if sentence_end == -1:
                sentence_end = text.rfind('！', start, end)
            if sentence_end == -1:
                sentence_end = text.rfind('？', start, end)
            if sentence_end == -1:
                sentence_end = end
            else:
                sentence_end += 1
            
            yield text[start:sentence_end]
            start = sentence_end - self.chunk_overlap
            
            if start < 0:
                start = 0
            if start >= text_length:
                break

class SentenceSplitter(BaseSplitter):
    """
    句子分割器
    """
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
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
        
        # 更全面的句子分割正则
        sentence_pattern = r'[。！？.!?]'
        sentences = re.split(sentence_pattern, text)
        chunks = []
        current_chunk = []
        current_length = 0
        start_time = time.time()
        
        for sentence in sentences:
            # 检查超时
            if time.time() - start_time > self.timeout:
                raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
            
            # 检查内存使用
            if self._check_memory_usage() > self.memory_limit:
                raise MemoryError(f"Memory limit exceeded while splitting text")
            
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_length = len(sentence)
            if current_length + sentence_length <= self.chunk_size:
                current_chunk.append(sentence)
                current_length += sentence_length
            else:
                chunks.append('。'.join(current_chunk) + '。')
                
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
                current_chunk.append(sentence)
                current_length += sentence_length
        
        if current_chunk:
            chunks.append('。'.join(current_chunk) + '。')
        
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
        
        # 更全面的句子分割正则
        sentence_pattern = r'[。！？.!?]'
        sentences = re.split(sentence_pattern, text)
        current_chunk = []
        current_length = 0
        start_time = time.time()
        
        for sentence in sentences:
            # 检查超时
            if time.time() - start_time > self.timeout:
                raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
            
            # 检查内存使用
            if self._check_memory_usage() > self.memory_limit:
                raise MemoryError(f"Memory limit exceeded while splitting text")
            
            sentence = sentence.strip()
            if not sentence:
                continue
            
            sentence_length = len(sentence)
            if current_length + sentence_length <= self.chunk_size:
                current_chunk.append(sentence)
                current_length += sentence_length
            else:
                yield '。'.join(current_chunk) + '。'
                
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
                current_chunk.append(sentence)
                current_length += sentence_length
        
        if current_chunk:
            yield '。'.join(current_chunk) + '。'

class ParagraphSplitter(BaseSplitter):
    """
    段落分割器
    """
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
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
        
        paragraphs = re.split(r'\n\s*\n', text)
        chunks = []
        current_chunk = []
        current_length = 0
        start_time = time.time()
        
        for paragraph in paragraphs:
            # 检查超时
            if time.time() - start_time > self.timeout:
                raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
            
            # 检查内存使用
            if self._check_memory_usage() > self.memory_limit:
                raise MemoryError(f"Memory limit exceeded while splitting text")
            
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            paragraph_length = len(paragraph)
            if current_length + paragraph_length <= self.chunk_size:
                current_chunk.append(paragraph)
                current_length += paragraph_length
            else:
                chunks.append('\n\n'.join(current_chunk))
                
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
                current_chunk.append(paragraph)
                current_length += paragraph_length
        
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))
        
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
        
        paragraphs = re.split(r'\n\s*\n', text)
        current_chunk = []
        current_length = 0
        start_time = time.time()
        
        for paragraph in paragraphs:
            # 检查超时
            if time.time() - start_time > self.timeout:
                raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
            
            # 检查内存使用
            if self._check_memory_usage() > self.memory_limit:
                raise MemoryError(f"Memory limit exceeded while splitting text")
            
            paragraph = paragraph.strip()
            if not paragraph:
                continue
            
            paragraph_length = len(paragraph)
            if current_length + paragraph_length <= self.chunk_size:
                current_chunk.append(paragraph)
                current_length += paragraph_length
            else:
                yield '\n\n'.join(current_chunk)
                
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
                current_chunk.append(paragraph)
                current_length += paragraph_length
        
        if current_chunk:
            yield '\n\n'.join(current_chunk)

class RecursiveSplitter(BaseSplitter):
    """
    递归分割器
    """
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        super().__init__(chunk_size, chunk_overlap)
        self.splitters = [
            ('\n\s*\n', 'paragraph'),
            ('[。！？.!?]', 'sentence'),
            (' ', 'word'),
            ('', 'character')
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
        
        return self._recursive_split(text, 0)
    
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
    
    def _recursive_split(self, text: str, splitter_index: int) -> List[str]:
        """
        递归分割文本
        
        Args:
            text: 要分割的文本
            splitter_index: 当前使用的分割器索引
            
        Returns:
            分割后的文本块列表
        """
        # 检查超时
        start_time = time.time()
        if time.time() - start_time > self.timeout:
            raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
        
        # 检查内存使用
        if self._check_memory_usage() > self.memory_limit:
            raise MemoryError(f"Memory limit exceeded while splitting text")
        
        if len(text) <= self.chunk_size:
            return [text]
        
        if splitter_index >= len(self.splitters):
            return self._split_by_character(text)
        
        separator, _ = self.splitters[splitter_index]
        if separator:
            parts = re.split(separator, text)
            if len(parts) == 1:
                return self._recursive_split(text, splitter_index + 1)
            
            chunks = []
            current_chunk = []
            current_length = 0
            
            for part in parts:
                # 检查超时
                if time.time() - start_time > self.timeout:
                    raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
                
                part = part.strip()
                if not part:
                    continue
                
                part_length = len(part)
                if current_length + part_length <= self.chunk_size:
                    current_chunk.append(part)
                    current_length += part_length
                else:
                    chunks.append(separator.join(current_chunk) + separator)
                    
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
            
            if current_chunk:
                chunks.append(separator.join(current_chunk))
            
            return chunks
        else:
            return self._recursive_split(text, splitter_index + 1)

    def _split_by_character(self, text: str) -> List[str]:
        """
        按字符分割文本
        
        Args:
            text: 要分割的文本
            
        Returns:
            分割后的文本块列表
        """
        chunks = []
        start = 0
        text_length = len(text)
        start_time = time.time()
        
        while start < text_length:
            # 检查超时
            if time.time() - start_time > self.timeout:
                raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
            
            end = start + self.chunk_size
            chunks.append(text[start:end])
            start = end - self.chunk_overlap
            
            if start >= text_length:
                break
        
        return chunks

class SemanticSplitter(BaseSplitter):
    """
    语义分割器（基于简单的启发式规则）
    """
    def __init__(self, chunk_size: int = DEFAULT_CHUNK_SIZE, chunk_overlap: int = DEFAULT_CHUNK_OVERLAP):
        super().__init__(chunk_size, chunk_overlap)
        # 定义语义边界标记
        self.semantic_boundaries = [
            '。', '！', '？', '.', '!', '?',
            '\n\n', '\n\t',
            '，', ',', '；', ';'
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
        current_pos = 0
        text_length = len(text)
        start_time = time.time()
        
        while current_pos < text_length:
            # 检查超时
            if time.time() - start_time > self.timeout:
                raise TimeoutError(f"Text splitting timed out after {self.timeout} seconds")
            
            # 检查内存使用
            if self._check_memory_usage() > self.memory_limit:
                raise MemoryError(f"Memory limit exceeded while splitting text")
            
            # 计算当前chunk的结束位置
            end_pos = current_pos + self.chunk_size
            if end_pos >= text_length:
                chunks.append(text[current_pos:])
                break
            
            # 尝试在语义边界处分割
            best_split_pos = end_pos
            for boundary in self.semantic_boundaries:
                split_pos = text.rfind(boundary, current_pos, end_pos)
                if split_pos != -1:
                    best_split_pos = split_pos + len(boundary)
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

class SplitterFactory:
    """
    分割器工厂类
    """
    @staticmethod
    def get_splitter(splitter_type: str, **kwargs) -> BaseSplitter:
        """
        获取分割器实例
        
        Args:
            splitter_type: 分割器类型
            **kwargs: 分割器参数
            
        Returns:
            分割器实例
            
        Raises:
            ValueError: 不支持的分割器类型
        """
        if splitter_type == 'fixed':
            return FixedLengthSplitter(**kwargs)
        elif splitter_type == 'sentence':
            return SentenceSplitter(**kwargs)
        elif splitter_type == 'paragraph':
            return ParagraphSplitter(**kwargs)
        elif splitter_type == 'recursive':
            return RecursiveSplitter(**kwargs)
        elif splitter_type == 'semantic':
            return SemanticSplitter(**kwargs)
        elif splitter_type == 'token':
            return TokenSplitter(**kwargs)
        elif splitter_type == 'hierarchical':
            return HierarchicalSplitter(**kwargs)
        elif splitter_type == 'content_aware':
            return ContentAwareSplitter(**kwargs)
        elif splitter_type == 'regex':
            return RegexSplitter(**kwargs)
        elif splitter_type == 'custom_boundary':
            return CustomBoundarySplitter(**kwargs)
        elif splitter_type == 'fixed_size':
            return FixedSizeSplitter(**kwargs)
        elif splitter_type == 'markdown':
            return MarkdownSplitter(**kwargs)
        elif splitter_type == 'html':
            return HTMLSplitter(**kwargs)
        elif splitter_type == 'code':
            return CodeSplitter(**kwargs)
        elif splitter_type == 'smart':
            return SmartSplitter(**kwargs)
        elif splitter_type == 'keyword':
            return KeywordSplitter(**kwargs)
        elif splitter_type == 'table':
            return TableSplitter(**kwargs)
        elif splitter_type == 'qa':
            return QuestionAnswerSplitter(**kwargs)
        elif splitter_type == 'log':
            return LogSplitter(**kwargs)
        elif splitter_type == 'xml':
            return XMLSplitter(**kwargs)
        elif splitter_type == 'json':
            return JSONSplitter(**kwargs)
        else:
            raise ValueError(f"Unsupported splitter type: {splitter_type}")

def split_text(text: str, splitter_type: str = 'recursive', **kwargs) -> List[str]:
    """
    分割文本
    
    Args:
        text: 要分割的文本
        splitter_type: 分割器类型
        **kwargs: 分割器参数
        
    Returns:
        分割后的文本块列表
    """
    # 生成缓存键
    cache_key = f"{splitter_type}_{hash(text)}_{hash(str(kwargs))}"
    
    # 检查缓存
    cached_result = splitter_cache.get(cache_key)
    if cached_result:
        return cached_result
    
    try:
        splitter = SplitterFactory.get_splitter(splitter_type, **kwargs)
        result = splitter.split(text)
        
        # 保存缓存
        splitter_cache.set(cache_key, result)
        
        return result
    finally:
        # 清理内存
        gc.collect()

def split_text_streaming(text: str, splitter_type: str = 'recursive', **kwargs) -> Generator[str, None, None]:
    """
    流式分割文本
    
    Args:
        text: 要分割的文本
        splitter_type: 分割器类型
        **kwargs: 分割器参数
        
    Yields:
        分割后的文本块
    """
    splitter = SplitterFactory.get_splitter(splitter_type, **kwargs)
    for chunk in splitter.split_streaming(text):
        yield chunk
