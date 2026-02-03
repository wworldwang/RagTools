"""
表格分块策略
"""

import time
import re
from typing import List, Generator, Dict, Any
from .base_splitter import BaseSplitter

class TableSplitter(BaseSplitter):
    """
    表格分块策略，专门用于处理表格数据
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, preserve_headers: bool = True):
        """
        初始化表格分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            preserve_headers: 是否在所有块中保留表头
        """
        super().__init__(chunk_size, chunk_overlap)
        self.preserve_headers = preserve_headers
        # 表格格式模式
        self.table_patterns = {
            'markdown': r'^\|.*\|$',
            'csv': r'^[^,\n]+(,[^,\n]+)+$',
            'tsv': r'^[^\t\n]+(\t[^\t\n]+)+$',
            'html': r'<table[^>]*>.*?</table>',
            'excel': r'^[^\t\n]+(\t[^\t\n]+)+$'
        }
    
    def split(self, text: str) -> List[str]:
        """
        分割表格文本
        
        Args:
            text: 要分割的表格文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        start_time = time.time()
        
        # 检测表格格式
        table_format = self._detect_table_format(text)
        
        # 根据格式解析表格
        if table_format == 'markdown':
            rows = self._parse_markdown_table(text)
        elif table_format == 'csv':
            rows = self._parse_csv_table(text)
        elif table_format == 'tsv':
            rows = self._parse_tsv_table(text)
        elif table_format == 'html':
            rows = self._parse_html_table(text)
        else:
            # 默认按行分割
            rows = [line for line in text.split('\n') if line.strip()]
        
        if not rows:
            return [text]
        
        # 提取表头
        headers = rows[0] if rows else ""
        
        # 分割表格
        chunks = []
        current_chunk = []
        current_size = 0
        
        for i, row in enumerate(rows):
            row_size = len(row)
            
            # 如果当前块为空，添加表头
            if not current_chunk and self.preserve_headers and headers:
                current_chunk.append(headers)
                current_size += len(headers)
            
            # 检查是否需要开始新的块
            if current_size + row_size > self.chunk_size and current_chunk:
                chunks.append('\n'.join(current_chunk))
                
                # 开始新块，保留表头
                current_chunk = []
                current_size = 0
                if self.preserve_headers and headers:
                    current_chunk.append(headers)
                    current_size += len(headers)
            
            # 添加当前行
            current_chunk.append(row)
            current_size += row_size
        
        # 添加最后一个块
        if current_chunk:
            chunks.append('\n'.join(current_chunk))
        
        end_time = time.time()
        self.last_split_time = end_time - start_time
        
        return chunks
    
    def split_streaming(self, text: str) -> Generator[str, None, None]:
        """
        流式分割表格文本
        
        Args:
            text: 要分割的表格文本
            
        Yields:
            分割后的文本块
        """
        for chunk in self.split(text):
            yield chunk
    
    def _detect_table_format(self, text: str) -> str:
        """
        检测表格格式
        
        Args:
            text: 表格文本
            
        Returns:
            表格格式类型
        """
        lines = text.strip().split('\n')
        
        # 检查Markdown表格
        if all(re.match(self.table_patterns['markdown'], line.strip()) for line in lines[:3]):
            return 'markdown'
        
        # 检查CSV表格
        if all(re.match(self.table_patterns['csv'], line.strip()) for line in lines[:3]):
            return 'csv'
        
        # 检查TSV表格
        if all(re.match(self.table_patterns['tsv'], line.strip()) for line in lines[:3]):
            return 'tsv'
        
        # 检查HTML表格
        if re.search(self.table_patterns['html'], text, re.DOTALL):
            return 'html'
        
        # 默认返回markdown格式
        return 'markdown'
    
    def _parse_markdown_table(self, text: str) -> List[str]:
        """
        解析Markdown表格
        
        Args:
            text: Markdown表格文本
            
        Returns:
            表格行列表
        """
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        # 过滤掉分隔行
        rows = [line for line in lines if not re.match(r'^\|[\s\-:]+\|$', line)]
        return rows
    
    def _parse_csv_table(self, text: str) -> List[str]:
        """
        解析CSV表格
        
        Args:
            text: CSV表格文本
            
        Returns:
            表格行列表
        """
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        return lines
    
    def _parse_tsv_table(self, text: str) -> List[str]:
        """
        解析TSV表格
        
        Args:
            text: TSV表格文本
            
        Returns:
            表格行列表
        """
        lines = [line.strip() for line in text.split('\n') if line.strip()]
        return lines
    
    def _parse_html_table(self, text: str) -> List[str]:
        """
        解析HTML表格
        
        Args:
            text: HTML表格文本
            
        Returns:
            表格行列表
        """
        # 简单的HTML表格解析
        rows = []
        
        # 提取表格内容
        table_match = re.search(r'<table[^>]*>(.*?)</table>', text, re.DOTALL)
        if table_match:
            table_content = table_match.group(1)
            
            # 提取所有行
            row_matches = re.findall(r'<tr[^>]*>(.*?)</tr>', table_content, re.DOTALL)
            for row_match in row_matches:
                # 提取单元格内容
                cell_matches = re.findall(r'<t[dh][^>]*>(.*?)</t[dh]>', row_match, re.DOTALL)
                row = '|'.join([cell.strip() for cell in cell_matches])
                if row:
                    rows.append(row)
        
        return rows
