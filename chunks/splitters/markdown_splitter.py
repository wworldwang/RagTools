"""
Markdown分块策略
"""

import time
import re
from typing import List, Generator, Dict, Any
from .base_splitter import BaseSplitter

class MarkdownSplitter(BaseSplitter):
    """
    Markdown分块策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, preserve_structure: bool = True):
        """
        初始化Markdown分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            preserve_structure: 是否保持Markdown结构
        """
        super().__init__(chunk_size, chunk_overlap)
        self.preserve_structure = preserve_structure
        # 定义Markdown元素的优先级
        self.element_priority = {
            'heading1': 1,
            'heading2': 2,
            'heading3': 3,
            'heading4': 4,
            'heading5': 5,
            'heading6': 6,
            'code_block': 7,
            'list': 8,
            'quote': 9,
            'paragraph': 10
        }

    def split(self, text: str) -> List[str]:
        """
        分割Markdown文本
        
        Args:
            text: 要分割的Markdown文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        # 解析Markdown结构
        elements = self._parse_markdown(text)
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
            
            # 如果是高优先级元素（如标题），考虑开始新的chunk
            if self.preserve_structure and element['type'] in ['heading1', 'heading2']:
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
        流式分割Markdown文本
        
        Args:
            text: 要分割的Markdown文本
            
        Yields:
            分割后的文本块
        """
        for chunk in self.split(text):
            yield chunk
    
    def _parse_markdown(self, text: str) -> List[Dict[str, Any]]:
        """
        解析Markdown文本为元素列表
        
        Args:
            text: Markdown文本
            
        Returns:
            Markdown元素列表
        """
        elements = []
        lines = text.split('\n')
        i = 0
        
        while i < len(lines):
            line = lines[i].rstrip()
            
            # 检测代码块
            if line.startswith('```'):
                code_block = self._parse_code_block(lines, i)
                elements.append(code_block)
                i = code_block['end_line'] + 1
                continue
            
            # 检测标题
            heading = self._parse_heading(line)
            if heading:
                elements.append(heading)
                i += 1
                continue
            
            # 检测列表
            list_item = self._parse_list_item(line)
            if list_item:
                elements.append(list_item)
                i += 1
                continue
            
            # 检测引用
            if line.startswith('>'):
                elements.append({'type': 'quote', 'text': line})
                i += 1
                continue
            
            # 检测空行
            if not line.strip():
                elements.append({'type': 'empty', 'text': ''})
                i += 1
                continue
            
            # 普通段落
            elements.append({'type': 'paragraph', 'text': line})
            i += 1
        
        return elements
    
    def _parse_code_block(self, lines: List[str], start_line: int) -> Dict[str, Any]:
        """
        解析代码块
        
        Args:
            lines: 文本行列表
            start_line: 开始行号
            
        Returns:
            代码块元素
        """
        start_line_text = lines[start_line]
        language = start_line_text[3:].strip()
        
        code_lines = []
        i = start_line + 1
        
        while i < len(lines):
            if lines[i].startswith('```'):
                break
            code_lines.append(lines[i])
            i += 1
        
        code_text = '\n'.join(code_lines)
        return {
            'type': 'code_block',
            'text': f"```{language}\n{code_text}\n```",
            'end_line': i
        }
    
    def _parse_heading(self, line: str) -> Dict[str, Any]:
        """
        解析标题
        
        Args:
            line: 文本行
            
        Returns:
            标题元素或None
        """
        if line.startswith('#'):
            level = 0
            for char in line:
                if char == '#':
                    level += 1
                else:
                    break
            
            if 1 <= level <= 6:
                heading_type = f'heading{level}'
                return {
                    'type': heading_type,
                    'text': line
                }
        
        return None
    
    def _parse_list_item(self, line: str) -> Dict[str, Any]:
        """
        解析列表项
        
        Args:
            line: 文本行
            
        Returns:
            列表元素或None
        """
        # 无序列表
        if line.strip().startswith(('-', '*', '+')):
            return {
                'type': 'list',
                'text': line
            }
        
        # 有序列表
        match = re.match(r'^\s*\d+\.\s+', line)
        if match:
            return {
                'type': 'list',
                'text': line
            }
        
        return None
