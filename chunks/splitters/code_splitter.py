"""
代码分块策略
"""

import time
import re
from typing import List, Generator, Dict, Any
from .base_splitter import BaseSplitter

class CodeSplitter(BaseSplitter):
    """
    代码分块策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, language: str = 'python'):
        """
        初始化代码分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            language: 编程语言
        """
        super().__init__(chunk_size, chunk_overlap)
        self.language = language
        # 定义不同语言的代码结构模式
        self.patterns = {
            'python': {
                'function': r'def\s+\w+\s*\([^)]*\)\s*:',
                'class': r'class\s+\w+\s*(?:\([^)]*\))?\s*:',
                'comment': r'#.*$',
                'docstring': r'""".*?"""',
                'import': r'^(?:from\s+\S+\s+)?import\s+.*'
            },
            'javascript': {
                'function': r'function\s+\w+\s*\([^)]*\)\s*\{',
                'class': r'class\s+\w+\s*\{',
                'comment': r'//.*$|/\*[\s\S]*?\*/',
                'arrow_function': r'\w+\s*=\s*\([^)]*\)\s*=>',
                'import': r'^(?:const|let|var)\s+\w+\s*=\s*require\([^)]+\)'
            },
            'java': {
                'function': r'(?:public|private|protected)?\s*(?:static)?\s*\w+\s+\w+\s*\([^)]*\)\s*\{',
                'class': r'(?:public|private|protected)?\s*class\s+\w+',
                'comment': r'//.*$|/\*[\s\S]*?\*/',
                'import': r'^import\s+.*;'
            },
            'cpp': {
                'function': r'\w+\s+\w+\s*\([^)]*\)\s*\{',
                'class': r'class\s+\w+',
                'comment': r'//.*$|/\*[\s\S]*?\*/',
                'include': r'^#include\s*<[^>]+>'
            },
            'go': {
                'function': r'func\s+\w+\s*\([^)]*\)(?:\s*\w+)?\s*\{',
                'struct': r'type\s+\w+\s+struct',
                'comment': r'//.*$|/\*[\s\S]*?\*/',
                'import': r'^import\s+\('
            }
        }
    
    def split(self, text: str) -> List[str]:
        """
        分割代码文本
        
        Args:
            text: 要分割的代码文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        # 解析代码结构
        elements = self._parse_code(text)
        if not elements:
            return []
        
        chunks = []
        current_chunk = []
        current_length = 0
        start_time = time.time()
        
        for element in elements:
            # 检查超时
            self._check_timeout(start_time)
            
            # 检查内存使用
            self._check_memory()
            
            element_text = element['text']
            element_length = len(element_text)
            
            # 如果是重要结构（如函数、类），考虑开始新的chunk
            if element['type'] in ['function', 'class', 'struct']:
                if current_chunk and current_length + element_length > self.chunk_size:
                    # 完成当前chunk
                    chunks.append('\n'.join(current_chunk))
                    current_chunk = []
                    current_length = 0
            
            if current_length + element_length <= self.chunk_size:
                current_chunk.append(element_text)
                current_length += element_length
            else:
                # 完成当前chunk
                chunks.append('\n'.join(current_chunk))
                
                # 添加重叠部分
                overlap_size = 0
                overlap_elements = []
                for i in range(len(current_chunk)-1, -1, -1):
                    overlap_size += len(current_chunk[i])
                    overlap_elements.insert(0, current_chunk[i])
                    if overlap_size >= self.chunk_overlap:
                        break
                
                current_chunk = overlap_elements
                current_length = overlap_size
                current_chunk.append(element_text)
                current_length += element_length
        
        # 处理最后一个chunk
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        
        return chunks
    
    def split_streaming(self, text: str) -> Generator[str, None, None]:
        """
        流式分割代码文本
        
        Args:
            text: 要分割的代码文本
            
        Yields:
            分割后的文本块
        """
        for chunk in self.split(text):
            yield chunk
    
    def _parse_code(self, text: str) -> List[Dict[str, Any]]:
        """
        解析代码文本为元素列表
        
        Args:
            text: 代码文本
            
        Returns:
            代码元素列表
        """
        elements = []
        lines = text.split('\n')
        
        # 获取当前语言的模式
        patterns = self.patterns.get(self.language, self.patterns['python'])
        
        for line in lines:
            line_stripped = line.rstrip()
            if not line_stripped:
                elements.append({'type': 'empty', 'text': ''})
                continue
            
            # 检测函数定义
            if re.search(patterns.get('function', ''), line):
                elements.append({'type': 'function', 'text': line_stripped})
                continue
            
            # 检测类定义
            if re.search(patterns.get('class', ''), line):
                elements.append({'type': 'class', 'text': line_stripped})
                continue
            
            # 检测结构体定义
            if 'struct' in patterns and re.search(patterns['struct'], line):
                elements.append({'type': 'struct', 'text': line_stripped})
                continue
            
            # 检测注释
            if re.search(patterns.get('comment', ''), line):
                elements.append({'type': 'comment', 'text': line_stripped})
                continue
            
            # 检测文档字符串
            if 'docstring' in patterns and re.search(patterns['docstring'], line):
                elements.append({'type': 'docstring', 'text': line_stripped})
                continue
            
            # 检测import语句
            if 'import' in patterns and re.search(patterns['import'], line):
                elements.append({'type': 'import', 'text': line_stripped})
                continue
            
            # 普通代码行
            elements.append({'type': 'code', 'text': line_stripped})
        
        return elements
