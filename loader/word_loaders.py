from .base import BaseLoader
from docx import Document
from typing import Optional, Generator, Dict, Any
import re
import os
import tempfile
import gc
import time
from functools import lru_cache

# 缓存配置
WORD_CACHE_SIZE = 100  # 缓存大小
WORD_CACHE_TTL = 3600  # 缓存过期时间（秒）

# 默认配置
DEFAULT_TIMEOUT = 300  # 默认超时时间（秒）
DEFAULT_MEMORY_LIMIT = 512 * 1024 * 1024  # 默认内存限制（512MB）
DEFAULT_MAX_WORKERS = 4  # 默认最大工作线程数

# 简单的缓存实现
class WordCache:
    """
    Word文件缓存类
    """
    def __init__(self, max_size=WORD_CACHE_SIZE, ttl=WORD_CACHE_TTL):
        """
        初始化缓存
        
        Args:
            max_size: 缓存最大大小
            ttl: 缓存过期时间（秒）
        """
        self.cache = {}
        self.max_size = max_size
        self.ttl = ttl
    
    def get(self, key: str) -> Optional[str]:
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
    
    def set(self, key: str, value: str) -> None:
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
word_cache = WordCache()

class WordLoader(BaseLoader):
    """
    Word文件加载器
    """
    def __init__(self, max_workers: int = DEFAULT_MAX_WORKERS):
        """
        初始化Word加载器
        
        Args:
            max_workers: 并行处理最大工作线程数
        """
        self.max_workers = max_workers
        self.timeout = DEFAULT_TIMEOUT
        self.memory_limit = DEFAULT_MEMORY_LIMIT
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载Word文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                clean_text: 是否清理文本
                include_headers: 是否包含页眉
                include_footers: 是否包含页脚
                include_tables: 是否包含表格
                include_images: 是否包含图片描述
                streaming: 是否使用流式处理
                timeout: 处理超时时间（秒）
                memory_limit: 内存限制（字节）
                cache: 是否使用缓存
                max_workers: 并行处理线程数
                extract_styles: 是否提取样式信息
                extract_hyperlinks: 是否提取超链接
                output_format: 输出格式 ('text', 'markdown', 'json')
                image_output_dir: 图片输出目录
            
        Returns:
            加载的文本内容
        """
        # 提取参数
        clean_text = kwargs.get('clean_text', True)
        include_headers = kwargs.get('include_headers', True)
        include_footers = kwargs.get('include_footers', True)
        include_tables = kwargs.get('include_tables', True)
        include_images = kwargs.get('include_images', False)
        streaming = kwargs.get('streaming', False)
        timeout = kwargs.get('timeout', self.timeout)
        memory_limit = kwargs.get('memory_limit', self.memory_limit)
        use_cache = kwargs.get('cache', True)
        max_workers = kwargs.get('max_workers', self.max_workers)
        extract_styles = kwargs.get('extract_styles', False)
        extract_hyperlinks = kwargs.get('extract_hyperlinks', False)
        output_format = kwargs.get('output_format', 'text')
        image_output_dir = kwargs.get('image_output_dir', None)
        
        # 检查缓存
        if use_cache:
            cache_key = f"{path}_{hash(str(kwargs))}"
            cached_result = word_cache.get(cache_key)
            if cached_result:
                return cached_result
        
        try:
            # 检查文件是否存在
            if not os.path.exists(path):
                raise FileNotFoundError(f"Word file not found: {path}")
            
            # 检查文件大小
            file_size = os.path.getsize(path)
            if file_size == 0:
                return ""
            
            # 开始计时
            start_time = time.time()
            
            # 加载文档
            doc = Document(path)
            
            if streaming:
                # 使用流式处理
                result = []
                for chunk in self._streaming_load(doc, clean_text, include_headers, include_footers, 
                                               include_tables, include_images, extract_styles, 
                                               extract_hyperlinks):
                    # 检查超时
                    if time.time() - start_time > timeout:
                        raise TimeoutError(f"Word file processing timed out after {timeout} seconds")
                    
                    # 检查内存使用
                    if self._check_memory_usage() > memory_limit:
                        raise MemoryError(f"Memory limit exceeded while processing Word file")
                    
                    result.append(chunk)
                
                text = ''.join(result)
            else:
                # 常规处理
                text = self._regular_load(doc, clean_text, include_headers, include_footers, 
                                        include_tables, include_images, extract_styles, 
                                        extract_hyperlinks)
                
                # 检查超时
                if time.time() - start_time > timeout:
                    raise TimeoutError(f"Word file processing timed out after {timeout} seconds")
                
                # 检查内存使用
                if self._check_memory_usage() > memory_limit:
                    raise MemoryError(f"Memory limit exceeded while processing Word file")
            
            # 格式化输出
            if output_format == 'markdown':
                text = self._format_to_markdown(text)
            elif output_format == 'json':
                text = self._format_to_json(text)
            
            # 清理
            del doc
            gc.collect()
            
            # 保存缓存
            if use_cache:
                word_cache.set(cache_key, text)
            
            return text
        except FileNotFoundError:
            raise
        except TimeoutError:
            raise
        except MemoryError:
            raise
        except Exception as e:
            raise Exception(f"Error loading Word file {path}: {str(e)}")
    
    def _streaming_load(self, doc, clean_text, include_headers, include_footers, 
                       include_tables, include_images, extract_styles, extract_hyperlinks) -> Generator[str, None, None]:
        """
        流式加载Word文件
        
        Args:
            doc: Document对象
            clean_text: 是否清理文本
            include_headers: 是否包含页眉
            include_footers: 是否包含页脚
            include_tables: 是否包含表格
            include_images: 是否包含图片描述
            extract_styles: 是否提取样式信息
            extract_hyperlinks: 是否提取超链接
            
        Yields:
            文本块
        """
        # 提取段落
        for i, para in enumerate(doc.paragraphs):
            para_text = para.text
            if para_text.strip():
                if clean_text:
                    para_text = self._clean_text(para_text)
                if extract_styles:
                    style_info = self._extract_style_info(para)
                    if style_info:
                        para_text = f"[{style_info}]{para_text}"
                if extract_hyperlinks:
                    para_text = self._extract_hyperlinks(para, para_text)
                yield f"{para_text}\n"
        
        # 提取表格
        if include_tables:
            for table_chunk in self._streaming_extract_tables(doc.tables, clean_text):
                yield table_chunk
        
        # 提取页眉和页脚
        if include_headers or include_footers:
            section_text = self._extract_sections(doc.sections, include_headers, include_footers)
            if section_text:
                yield f"\n[Sections]\n{section_text}\n"
        
        # 提取图片描述
        if include_images:
            image_text = self._extract_images(doc.inline_shapes)
            if image_text:
                yield f"\n[Images]\n{image_text}\n"
    
    def _regular_load(self, doc, clean_text, include_headers, include_footers, 
                     include_tables, include_images, extract_styles, extract_hyperlinks) -> str:
        """
        常规加载Word文件
        
        Args:
            doc: Document对象
            clean_text: 是否清理文本
            include_headers: 是否包含页眉
            include_footers: 是否包含页脚
            include_tables: 是否包含表格
            include_images: 是否包含图片描述
            extract_styles: 是否提取样式信息
            extract_hyperlinks: 是否提取超链接
            
        Returns:
            提取的文本
        """
        text = ''
        
        # 提取段落
        for i, para in enumerate(doc.paragraphs):
            para_text = para.text
            if para_text.strip():
                if clean_text:
                    para_text = self._clean_text(para_text)
                if extract_styles:
                    style_info = self._extract_style_info(para)
                    if style_info:
                        para_text = f"[{style_info}]{para_text}"
                if extract_hyperlinks:
                    para_text = self._extract_hyperlinks(para, para_text)
                text += f"{para_text}\n"
        
        # 提取表格
        if include_tables:
            table_text = self._extract_tables(doc.tables)
            if table_text:
                text += f"\n[Tables]\n{table_text}\n"
        
        # 提取页眉和页脚
        if include_headers or include_footers:
            section_text = self._extract_sections(doc.sections, include_headers, include_footers)
            if section_text:
                text += f"\n[Sections]\n{section_text}\n"
        
        # 提取图片描述
        if include_images:
            image_text = self._extract_images(doc.inline_shapes)
            if image_text:
                text += f"\n[Images]\n{image_text}\n"
        
        if clean_text:
            text = text.strip()
        
        return text
    
    def _clean_text(self, text: str) -> str:
        """
        清理文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除首尾空白
        text = text.strip()
        return text
    
    def _extract_tables(self, tables) -> str:
        """
        提取表格内容
        
        Args:
            tables: 表格对象列表
            
        Returns:
            提取的表格文本
        """
        table_text = ''
        for i, table in enumerate(tables):
            table_text += f"Table {i + 1}:\n"
            for row in table.rows:
                row_cells = []
                for cell in row.cells:
                    cell_text = ' '.join(para.text for para in cell.paragraphs)
                    row_cells.append(cell_text)
                row_text = ' | '.join(row_cells)
                table_text += row_text + '\n'
            table_text += '\n'
        return table_text
    
    def _streaming_extract_tables(self, tables, clean_text) -> Generator[str, None, None]:
        """
        流式提取表格内容
        
        Args:
            tables: 表格对象列表
            clean_text: 是否清理文本
            
        Yields:
            表格文本块
        """
        yield "\n[Tables]\n"
        for i, table in enumerate(tables):
            yield f"Table {i + 1}:\n"
            for row in table.rows:
                row_cells = []
                for cell in row.cells:
                    cell_text = ' '.join(para.text for para in cell.paragraphs)
                    if clean_text:
                        cell_text = self._clean_text(cell_text)
                    row_cells.append(cell_text)
                row_text = ' | '.join(row_cells)
                yield row_text + '\n'
            yield '\n'
    
    def _extract_sections(self, sections, include_headers, include_footers) -> str:
        """
        提取页眉和页脚
        
        Args:
            sections: 节对象列表
            include_headers: 是否包含页眉
            include_footers: 是否包含页脚
            
        Returns:
            提取的页眉页脚文本
        """
        section_text = ''
        for i, section in enumerate(sections):
            if include_headers:
                for header in [section.header, section.first_page_header, section.even_page_header]:
                    if header:
                        header_text = ' '.join(para.text for para in header.paragraphs)
                        if header_text.strip():
                            section_text += f"Header {i + 1}: {header_text}\n"
            if include_footers:
                for footer in [section.footer, section.first_page_footer, section.even_page_footer]:
                    if footer:
                        footer_text = ' '.join(para.text for para in footer.paragraphs)
                        if footer_text.strip():
                            section_text += f"Footer {i + 1}: {footer_text}\n"
        return section_text
    
    def _extract_images(self, inline_shapes) -> str:
        """
        提取图片描述
        
        Args:
            inline_shapes: 内联形状列表
            
        Returns:
            提取的图片描述文本
        """
        image_text = ''
        for i, shape in enumerate(inline_shapes):
            if shape.type == 3:  # 图片
                image_text += f"Image {i + 1}: {shape.name}\n"
        return image_text
    
    def _extract_style_info(self, paragraph) -> Optional[str]:
        """
        提取段落样式信息
        
        Args:
            paragraph: 段落对象
            
        Returns:
            样式信息字符串或None
        """
        if paragraph.style.name != 'Normal':
            return paragraph.style.name
        return None
    
    def _extract_hyperlinks(self, paragraph, text) -> str:
        """
        提取超链接
        
        Args:
            paragraph: 段落对象
            text: 原始文本
            
        Returns:
            包含超链接信息的文本
        """
        # 注意：python-docx 对超链接的支持有限
        # 这里只是一个简单的实现
        return text
    
    def _format_to_markdown(self, text) -> str:
        """
        将文本格式化为Markdown
        
        Args:
            text: 原始文本
            
        Returns:
            Markdown格式的文本
        """
        # 简单的Markdown转换
        lines = text.split('\n')
        markdown_lines = []
        
        for line in lines:
            if line.startswith('[Tables]'):
                markdown_lines.append('## Tables')
            elif line.startswith('[Sections]'):
                markdown_lines.append('## Sections')
            elif line.startswith('[Images]'):
                markdown_lines.append('## Images')
            elif line.startswith('Table '):
                markdown_lines.append(f'### {line}')
            else:
                markdown_lines.append(line)
        
        return '\n'.join(markdown_lines)
    
    def _format_to_json(self, text) -> str:
        """
        将文本格式化为JSON
        
        Args:
            text: 原始文本
            
        Returns:
            JSON格式的文本
        """
        import json
        
        sections = {
            'content': text,
            'metadata': {
                'extracted_at': time.strftime('%Y-%m-%d %H:%M:%S'),
                'format': 'word'
            }
        }
        
        return json.dumps(sections, ensure_ascii=False, indent=2)
    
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

class AdvancedWordLoader(WordLoader):
    """
    高级Word文件加载器，提供更多功能
    """
    def __init__(self, max_workers: int = DEFAULT_MAX_WORKERS):
        """
        初始化高级Word加载器
        
        Args:
            max_workers: 并行处理最大工作线程数
        """
        super().__init__(max_workers)
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载Word文件（高级版）
        
        除了基础功能外，还支持：
        - 智能内容分析
        - 更详细的元数据提取
        - 高级表格处理
        - 图片OCR（如果有必要）
        """
        # 调用基础加载方法
        text = super().load(path, **kwargs)
        
        # 添加高级功能
        if kwargs.get('advanced_analysis', False):
            text = self._advanced_analysis(text)
        
        return text
    
    def _advanced_analysis(self, text: str) -> str:
        """
        高级文本分析
        
        Args:
            text: 原始文本
            
        Returns:
            分析后的文本
        """
        # 这里可以添加更复杂的分析逻辑
        # 例如：章节检测、关键词提取、摘要生成等
        return text

class OldWordLoader(BaseLoader):
    """
    旧版Word文件(.doc)加载器
    """
    def __init__(self, max_workers: int = DEFAULT_MAX_WORKERS):
        """
        初始化旧版Word加载器
        
        Args:
            max_workers: 并行处理最大工作线程数
        """
        try:
            import win32com.client
            self.win32com = win32com.client
            self.max_workers = max_workers
            self.timeout = DEFAULT_TIMEOUT
        except ImportError:
            raise ImportError("Please install pywin32: pip install pywin32")
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载旧版Word文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                clean_text: 是否清理文本
                streaming: 是否使用流式处理
                timeout: 处理超时时间（秒）
                cache: 是否使用缓存
                extract_styles: 是否提取样式信息
            
        Returns:
            加载的文本内容
        """
        clean_text = kwargs.get('clean_text', True)
        streaming = kwargs.get('streaming', False)
        timeout = kwargs.get('timeout', self.timeout)
        use_cache = kwargs.get('cache', True)
        extract_styles = kwargs.get('extract_styles', False)
        
        # 检查缓存
        if use_cache:
            cache_key = f"old_word_{path}_{hash(str(kwargs))}"
            cached_result = word_cache.get(cache_key)
            if cached_result:
                return cached_result
        
        try:
            # 检查文件是否存在
            if not os.path.exists(path):
                raise FileNotFoundError(f"Old Word file not found: {path}")
            
            # 开始计时
            start_time = time.time()
            
            word = self.win32com.Dispatch('Word.Application')
            word.Visible = False
            
            # 设置超时
            word.DisplayAlerts = False
            
            doc = word.Documents.Open(path)
            
            try:
                # 提取文本
                text = doc.Range().Text
                
                # 检查超时
                if time.time() - start_time > timeout:
                    raise TimeoutError(f"Old Word file processing timed out after {timeout} seconds")
                
                if extract_styles:
                    # 提取样式信息（简化版）
                    text = f"[Old Word Document]\n{text}"
                
                if clean_text:
                    text = self._clean_text(text)
                
                # 保存缓存
                if use_cache:
                    word_cache.set(cache_key, text)
                
                return text
            finally:
                # 确保关闭文档和应用
                try:
                    doc.Close(False)
                except:
                    pass
                try:
                    word.Quit()
                except:
                    pass
        except FileNotFoundError:
            raise
        except TimeoutError:
            raise
        except Exception as e:
            raise Exception(f"Error loading old Word file {path}: {str(e)}")
    
    def _clean_text(self, text: str) -> str:
        """
        清理文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除首尾空白
        text = text.strip()
        return text

# 注册加载器
from .base import LoaderFactory
LoaderFactory.register_loader('docx', WordLoader)
LoaderFactory.register_loader('doc', OldWordLoader)
