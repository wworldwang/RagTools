"""
HTML分块策略
"""

import time
import re
from typing import List, Generator, Dict, Any
from .base_splitter import BaseSplitter

class HTMLSplitter(BaseSplitter):
    """
    HTML分块策略
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, preserve_tags: bool = True):
        """
        初始化HTML分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            preserve_tags: 是否保持HTML标签的完整性
        """
        super().__init__(chunk_size, chunk_overlap)
        self.preserve_tags = preserve_tags
        # 定义块级HTML标签
        self.block_tags = [
            'div', 'p', 'h1', 'h2', 'h3', 'h4', 'h5', 'h6',
            'ul', 'ol', 'li', 'table', 'tr', 'td', 'th',
            'blockquote', 'pre', 'code', 'header', 'footer', 'section',
            'article', 'aside', 'nav', 'main', 'figure', 'figcaption'
        ]
        # 定义行内HTML标签
        self.inline_tags = [
            'span', 'a', 'strong', 'em', 'b', 'i', 'u', 'code',
            'sub', 'sup', 'small', 'mark', 'del', 'ins', 'abbr',
            'acronym', 'cite', 'dfn', 'kbd', 'samp', 'var', 'time'
        ]

    def split(self, text: str) -> List[str]:
        """
        分割HTML文本
        
        Args:
            text: 要分割的HTML文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        # 解析HTML结构
        elements = self._parse_html(text)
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
            
            # 如果是块级元素且保持标签完整性，考虑开始新的chunk
            if self.preserve_tags and element['type'] == 'block':
                if current_chunk and current_length + element_length > self.chunk_size:
                    # 完成当前chunk
                    chunks.append(''.join(current_chunk))
                    current_chunk = []
                    current_length = 0
            
            if current_length + element_length <= self.chunk_size:
                current_chunk.append(element_text)
                current_length += element_length
            else:
                # 完成当前chunk
                chunks.append(''.join(current_chunk))
                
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
            chunks.append(''.join(current_chunk))
        
        return chunks
    
    def split_streaming(self, text: str) -> Generator[str, None, None]:
        """
        流式分割HTML文本
        
        Args:
            text: 要分割的HTML文本
            
        Yields:
            分割后的文本块
        """
        for chunk in self.split(text):
            yield chunk
    
    def _parse_html(self, text: str) -> List[Dict[str, Any]]:
        """
        解析HTML文本为元素列表
        
        Args:
            text: HTML文本
            
        Returns:
            HTML元素列表
        """
        elements = []
        i = 0
        
        while i < len(text):
            # 跳过空白字符
            if text[i].isspace():
                i += 1
                continue
            
            # 检测HTML标签
            if text[i] == '<':
                tag_info = self._parse_tag(text, i)
                if tag_info:
                    elements.append(tag_info)
                    i = tag_info['end_pos']
                    continue
            
            # 普通文本
            text_end = self._find_next_tag(text, i)
            if text_end == -1:
                text_end = len(text)
            
            text_content = text[i:text_end].strip()
            if text_content:
                elements.append({
                    'type': 'text',
                    'text': text_content
                })
            
            i = text_end
        
        return elements
    
    def _parse_tag(self, text: str, start_pos: int) -> Dict[str, Any]:
        """
        解析HTML标签
        
        Args:
            text: HTML文本
            start_pos: 开始位置
            
        Returns:
            标签信息
        """
        # 查找标签结束位置
        end_pos = text.find('>', start_pos)
        if end_pos == -1:
            return None
        
        # 提取标签内容
        tag_content = text[start_pos+1:end_pos]
        
        # 检查是否是注释
        if tag_content.startswith('!--'):
            comment_end = text.find('-->', start_pos)
            if comment_end != -1:
                return {
                    'type': 'comment',
                    'text': text[start_pos:comment_end+3],
                    'end_pos': comment_end + 3
                }
            return None
        
        # 检查是否是自闭合标签
        is_self_closing = tag_content.endswith('/')
        if is_self_closing:
            tag_name = tag_content[:-1].strip().split()[0]
        else:
            tag_name = tag_content.strip().split()[0]
        
        # 确定标签类型
        if tag_name in self.block_tags:
            tag_type = 'block'
        elif tag_name in self.inline_tags:
            tag_type = 'inline'
        else:
            tag_type = 'other'
        
        return {
            'type': tag_type,
            'tag': tag_name,
            'text': text[start_pos:end_pos+1],
            'end_pos': end_pos + 1
        }
    
    def _find_next_tag(self, text: str, start_pos: int) -> int:
        """
        查找下一个HTML标签的位置
        
        Args:
            text: HTML文本
            start_pos: 开始位置
            
        Returns:
            下一个标签的位置，如果没有则返回-1
        """
        return text.find('<', start_pos)
