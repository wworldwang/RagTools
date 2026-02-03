"""
智能分块策略
"""

import time
import re
from typing import List, Generator, Dict, Any
from .base_splitter import BaseSplitter
from .markdown_splitter import MarkdownSplitter
from .html_splitter import HTMLSplitter
from .code_splitter import CodeSplitter

class SmartSplitter(BaseSplitter):
    """
    智能分块策略，根据文本特征自动选择最合适的分割策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, auto_detect: bool = True):
        """
        初始化智能分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            auto_detect: 是否自动检测文本类型
        """
        super().__init__(chunk_size, chunk_overlap)
        self.auto_detect = auto_detect
        # 初始化各种分块器
        self.markdown_splitter = MarkdownSplitter(chunk_size, chunk_overlap)
        self.html_splitter = HTMLSplitter(chunk_size, chunk_overlap)
        self.code_splitter = CodeSplitter(chunk_size, chunk_overlap)
        # 定义文本类型检测规则
        self.type_patterns = {
            'markdown': [
                r'^#{1,6}\s+',  # 标题
                r'^\s*[-*+]\s+',  # 无序列表
                r'^\s*\d+\.\s+',  # 有序列表
                r'^>\s+',  # 引用
                r'```',  # 代码块
                r'\*\*.*\*\*',  # 粗体
                r'\*.*\*',  # 斜体
                r'\[.*\]\(.*\)'  # 链接
            ],
            'html': [
                r'<[^>]+>',  # HTML标签
                r'&[a-zA-Z]+;'  # HTML实体
            ],
            'code': {
                'python': [
                    r'def\s+\w+\s*\([^)]*\)\s*:',  # 函数定义
                    r'class\s+\w+\s*:',  # 类定义
                    r'import\s+\w+',  # import语句
                    r'from\s+\w+\s+import'  # from...import语句
                ],
                'javascript': [
                    r'function\s+\w+\s*\([^)]*\)\s*\{',  # 函数定义
                    r'const\s+\w+\s*=\s*\([^)]*\)\s*=>',  # 箭头函数
                    r'class\s+\w+\s*\{',  # 类定义
                    r'import\s+.*from'  # import语句
                ],
                'java': [
                    r'(public|private|protected)?\s*(static)?\s*\w+\s+\w+\s*\([^)]*\)\s*\{',  # 方法定义
                    r'class\s+\w+',  # 类定义
                    r'import\s+.*;'  # import语句
                ],
                'cpp': [
                    r'\w+\s+\w+\s*\([^)]*\)\s*\{',  # 函数定义
                    r'class\s+\w+',  # 类定义
                    r'#include\s*<[^>]+>'  # include语句
                ]
            }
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
        
        # 自动检测文本类型
        if self.auto_detect:
            text_type = self._detect_text_type(text)
        else:
            text_type = 'plain'
        
        # 根据文本类型选择合适的分块器
        if text_type == 'markdown':
            return self.markdown_splitter.split(text)
        elif text_type == 'html':
            return self.html_splitter.split(text)
        elif text_type in self.code_splitter.patterns:
            self.code_splitter.language = text_type
            return self.code_splitter.split(text)
        else:
            # 使用默认的分块策略（句子分割）
            from ..chunkers import SentenceSplitter
            splitter = SentenceSplitter(self.chunk_size, self.chunk_overlap)
            return splitter.split(text)
    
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
    
    def _detect_text_type(self, text: str) -> str:
        """
        检测文本类型
        
        Args:
            text: 要检测的文本
            
        Returns:
            文本类型
        """
        # 检测Markdown
        markdown_score = self._calculate_score(text, self.type_patterns['markdown'])
        
        # 检测HTML
        html_score = self._calculate_score(text, self.type_patterns['html'])
        
        # 检测代码
        code_scores = {}
        for language, patterns in self.type_patterns['code'].items():
            code_scores[language] = self._calculate_score(text, patterns)
        
        # 找出得分最高的类型
        scores = {
            'markdown': markdown_score,
            'html': html_score,
            **code_scores
        }
        
        # 如果所有得分都很低，返回plain
        max_score = max(scores.values())
        if max_score < 3:  # 阈值，可以根据需要调整
            return 'plain'
        
        # 返回得分最高的类型
        return max(scores, key=scores.get)
    
    def _calculate_score(self, text: str, patterns: List[str]) -> int:
        """
        计算文本匹配模式的得分
        
        Args:
            text: 要分析的文本
            patterns: 模式列表
            
        Returns:
            得分
        """
        score = 0
        for pattern in patterns:
            matches = re.findall(pattern, text, re.MULTILINE)
            score += len(matches)
        return score
