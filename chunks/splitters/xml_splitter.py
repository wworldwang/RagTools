"""
XML分块策略
"""

import time
import re
from typing import List, Generator, Dict, Any
from .base_splitter import BaseSplitter

class XMLSplitter(BaseSplitter):
    """
    XML分块策略，专门用于处理XML文档
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, preserve_tags: bool = True):
        """
        初始化XML分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            preserve_tags: 是否保留XML标签
        """
        super().__init__(chunk_size, chunk_overlap)
        self.preserve_tags = preserve_tags
        # XML标签模式
        self.xml_patterns = {
            'opening_tag': r'<([^/!][^>]*)>',
            'closing_tag': r'</([^>]+)>',
            'self_closing_tag': r'<([^>]+)/>',
            'comment': r'<!--[\s\S]*?-->',
            'cdata': r'<!\[CDATA\[[\s\S]*?\]\]>',
            'processing_instruction': r'<\?[^>]*\?>',
            'doctype': r'<!DOCTYPE[^>]*>'
        }
    
    def split(self, text: str) -> List[str]:
        """
        分割XML文本
        
        Args:
            text: 要分割的XML文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        start_time = time.time()
        
        # 解析XML元素
        xml_elements = self._parse_xml_elements(text)
        
        if not xml_elements:
            # 如果没有找到XML元素，使用默认的分块策略
            from ..chunkers import SentenceSplitter
            splitter = SentenceSplitter(self.chunk_size, self.chunk_overlap)
            return splitter.split(text)
        
        # 分割XML元素
        chunks = []
        current_chunk = []
        current_size = 0
        
        for element in xml_elements:
            element_size = len(element)
            
            if current_size + element_size > self.chunk_size and current_chunk:
                chunks.append(''.join(current_chunk))
                current_chunk = []
                current_size = 0
            
            current_chunk.append(element)
            current_size += element_size
        
        # 添加最后一个块
        if current_chunk:
            chunks.append(''.join(current_chunk))
        
        end_time = time.time()
        self.last_split_time = end_time - start_time
        
        return chunks
    
    def split_streaming(self, text: str) -> Generator[str, None, None]:
        """
        流式分割XML文本
        
        Args:
            text: 要分割的XML文本
            
        Yields:
            分割后的文本块
        """
        for chunk in self.split(text):
            yield chunk
    
    def _parse_xml_elements(self, text: str) -> List[str]:
        """
        解析XML元素
        
        Args:
            text: XML文本
            
        Returns:
            XML元素列表
        """
        elements = []
        
        # 移除注释、CDATA等特殊部分
        text = re.sub(self.xml_patterns['comment'], '', text)
        text = re.sub(self.xml_patterns['cdata'], '', text)
        text = re.sub(self.xml_patterns['processing_instruction'], '', text)
        text = re.sub(self.xml_patterns['doctype'], '', text)
        
        # 解析XML元素
        i = 0
        while i < len(text):
            # 查找开始标签
            opening_match = re.search(self.xml_patterns['opening_tag'], text[i:])
            if not opening_match:
                break
            
            tag_name = opening_match.group(1).split()[0]
            start_pos = i + opening_match.start()
            
            # 检查是否是自闭合标签
            if opening_match.group(0).endswith('/>'):
                elements.append(opening_match.group(0))
                i = start_pos + len(opening_match.group(0))
                continue
            
            # 查找结束标签
            closing_pattern = f'</{re.escape(tag_name)}>'
            closing_match = re.search(closing_pattern, text[start_pos:])
            
            if closing_match:
                end_pos = start_pos + closing_match.end()
                element = text[start_pos:end_pos]
                elements.append(element)
                i = end_pos
            else:
                # 没有找到结束标签，跳过
                i = start_pos + len(opening_match.group(0))
        
        return elements
    
    def _extract_text_content(self, xml_element: str) -> str:
        """
        提取XML元素的文本内容
        
        Args:
            xml_element: XML元素
            
        Returns:
            文本内容
        """
        # 移除所有标签
        text = re.sub(r'<[^>]+>', '', xml_element)
        return text.strip()
    
    def _extract_tag_hierarchy(self, xml_element: str) -> List[str]:
        """
        提取XML元素的标签层级
        
        Args:
            xml_element: XML元素
            
        Returns:
            标签层级列表
        """
        tags = []
        matches = re.findall(self.xml_patterns['opening_tag'], xml_element)
        for match in matches:
            tag_name = match.split()[0]
            tags.append(tag_name)
        return tags
