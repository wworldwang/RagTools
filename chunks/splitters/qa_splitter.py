"""
问答分块策略
"""

import time
import re
from typing import List, Generator, Dict, Any
from .base_splitter import BaseSplitter

class QuestionAnswerSplitter(BaseSplitter):
    """
    问答分块策略，专门用于处理问答对
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, preserve_qa_pairs: bool = True):
        """
        初始化问答分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            preserve_qa_pairs: 是否保持问答对的完整性
        """
        super().__init__(chunk_size, chunk_overlap)
        self.preserve_qa_pairs = preserve_qa_pairs
        # 问答模式
        self.qa_patterns = {
            'question': [
                r'^[Qq][：:]\s*',
                r'^[Qq]uestion\s*[:：]\s*',
                r'^[？?]\s*',
                r'^问\s*[:：]\s*',
                r'^问题\s*[:：]\s*'
            ],
            'answer': [
                r'^[Aa][：:]\s*',
                r'^[Aa]nswer\s*[:：]\s*',
                r'^[！!]\s*',
                r'^答\s*[:：]\s*',
                r'^回答\s*[:：]\s*'
            ],
            'qa_pair': [
                r'([Qq][：:].*?\n[Aa][：:].*?)(?=\n[Qq][：:]|$)',
                r'([？?].*?\n[！!].*?)(?=\n[？?]|$)',
                r'(问[:：].*?\n答[:：].*?)(?=\n问[:：]|$)'
            ]
        }
    
    def split(self, text: str) -> List[str]:
        """
        分割问答文本
        
        Args:
            text: 要分割的问答文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        start_time = time.time()
        
        # 解析问答对
        qa_pairs = self._parse_qa_pairs(text)
        
        if not qa_pairs:
            # 如果没有找到问答对，使用默认的分块策略
            from ..chunkers import SentenceSplitter
            splitter = SentenceSplitter(self.chunk_size, self.chunk_overlap)
            return splitter.split(text)
        
        # 分割问答对
        chunks = []
        current_chunk = []
        current_size = 0
        
        for qa_pair in qa_pairs:
            qa_size = len(qa_pair)
            
            if self.preserve_qa_pairs:
                # 保持问答对完整性
                if current_size + qa_size > self.chunk_size and current_chunk:
                    chunks.append('\n\n'.join(current_chunk))
                    current_chunk = []
                    current_size = 0
                
                current_chunk.append(qa_pair)
                current_size += qa_size
            else:
                # 可以分割问答对
                if current_size + qa_size > self.chunk_size and current_chunk:
                    chunks.append('\n\n'.join(current_chunk))
                    current_chunk = []
                    current_size = 0
                
                current_chunk.append(qa_pair)
                current_size += qa_size
        
        # 添加最后一个块
        if current_chunk:
            chunks.append('\n\n'.join(current_chunk))
        
        end_time = time.time()
        self.last_split_time = end_time - start_time
        
        return chunks
    
    def split_streaming(self, text: str) -> Generator[str, None, None]:
        """
        流式分割问答文本
        
        Args:
            text: 要分割的问答文本
            
        Yields:
            分割后的文本块
        """
        for chunk in self.split(text):
            yield chunk
    
    def _parse_qa_pairs(self, text: str) -> List[str]:
        """
        解析问答对
        
        Args:
            text: 问答文本
            
        Returns:
            问答对列表
        """
        qa_pairs = []
        lines = text.split('\n')
        
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            
            # 检查是否是问题
            if self._is_question(line):
                question = line
                answer = ""
                
                # 查找答案
                j = i + 1
                while j < len(lines) and not self._is_question(lines[j].strip()):
                    answer += lines[j] + "\n"
                    j += 1
                
                # 组合问答对
                if answer.strip():
                    qa_pairs.append(f"{question}\n{answer.strip()}")
                
                i = j
            else:
                i += 1
        
        return qa_pairs
    
    def _is_question(self, line: str) -> bool:
        """
        判断是否是问题
        
        Args:
            line: 文本行
            
        Returns:
            是否是问题
        """
        for pattern in self.qa_patterns['question']:
            if re.match(pattern, line.strip()):
                return True
        return False
    
    def _is_answer(self, line: str) -> bool:
        """
        判断是否是答案
        
        Args:
            line: 文本行
            
        Returns:
            是否是答案
        """
        for pattern in self.qa_patterns['answer']:
            if re.match(pattern, line.strip()):
                return True
        return False
