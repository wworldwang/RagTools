"""
基于token的分块策略
"""

import re
import time
from typing import List, Generator
from .base_splitter import BaseSplitter

class TokenSplitter(BaseSplitter):
    """
    基于token的分块策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, tokenizer: str = 'whitespace'):
        """
        初始化token分块器
        
        Args:
            chunk_size: 每个chunk的最大token数
            chunk_overlap: chunk之间的重叠token数
            tokenizer: tokenizer类型 ('whitespace', 'word', 'character')
        """
        super().__init__(chunk_size, chunk_overlap)
        self.tokenizer = tokenizer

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
        
        # 分词
        tokens = self._tokenize(text)
        if not tokens:
            return []
        
        chunks = []
        start = 0
        token_count = len(tokens)
        start_time = time.time()
        
        while start < token_count:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            # 计算当前chunk的结束位置
            end = start + self.chunk_size
            if end >= token_count:
                # 处理最后一个chunk
                chunks.append(' '.join(tokens[start:]))
                break
            
            # 尝试在词边界处分割
            chunks.append(' '.join(tokens[start:end]))
            
            # 更新起始位置，考虑重叠
            start = end - self.chunk_overlap
            
            if start < 0:
                start = 0
            if start >= token_count:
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
        
        # 分词
        tokens = self._tokenize(text)
        if not tokens:
            return
        
        start = 0
        token_count = len(tokens)
        start_time = time.time()
        
        while start < token_count:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            # 计算当前chunk的结束位置
            end = start + self.chunk_size
            if end >= token_count:
                # 处理最后一个chunk
                yield ' '.join(tokens[start:])
                break
            
            # 尝试在词边界处分割
            yield ' '.join(tokens[start:end])
            
            # 更新起始位置，考虑重叠
            start = end - self.chunk_overlap
            
            if start < 0:
                start = 0
            if start >= token_count:
                break
    
    def _tokenize(self, text: str) -> List[str]:
        """
        分词
        
        Args:
            text: 要分词的文本
            
        Returns:
            分词后的token列表
        """
        if self.tokenizer == 'whitespace':
            # 按空白分词
            return text.split()
        elif self.tokenizer == 'word':
            # 按词分词（支持中文和英文）
            # 英文单词
            english_words = re.findall(r'\b\w+\b', text)
            # 中文字符
            chinese_chars = re.findall(r'[\u4e00-\u9fa5]+', text)
            return english_words + chinese_chars
        elif self.tokenizer == 'character':
            # 按字符分词
            return list(text)
        else:
            # 默认按空白分词
            return text.split()
