from .base import BaseLoader
from PyPDF2 import PdfReader
from typing import Optional, List, Dict, Any, Generator, Iterator
import re
import os
import tempfile
import gc
import time
from concurrent.futures import ThreadPoolExecutor, as_completed, TimeoutError
import threading

# 尝试导入unstructured
_UnstructuredLoader = None
try:
    from unstructured.partition.pdf import partition_pdf
    _UnstructuredLoader = True
except ImportError:
    pass

# 尝试导入大模型相关库
_LLMSupport = None
try:
    import openai
    _LLMSupport = True
except ImportError:
    pass

# 全局配置
DEFAULT_MAX_WORKERS = min(8, os.cpu_count() * 2)
DEFAULT_TIMEOUT = 300  # 默认处理超时时间（秒）
DEFAULT_MEMORY_LIMIT = 2 * 1024 * 1024 * 1024  # 默认内存限制（2GB）

# 缓存管理
class SimpleCache:
    """
    简单的内存缓存实现
    """
    def __init__(self, max_size: int = 100):
        self.max_size = max_size
        self.cache = {}
        self.access_times = {}
        self.lock = threading.RLock()
    
    def get(self, key: str) -> Optional[Any]:
        with self.lock:
            if key in self.cache:
                # 更新访问时间
                self.access_times[key] = time.time()
                return self.cache[key]
            return None
    
    def set(self, key: str, value: Any) -> None:
        with self.lock:
            # 如果缓存已满，删除最久未使用的项
            if len(self.cache) >= self.max_size:
                oldest_key = min(self.access_times, key=lambda k: self.access_times[k])
                del self.cache[oldest_key]
                del self.access_times[oldest_key]
            
            self.cache[key] = value
            self.access_times[key] = time.time()
    
    def clear(self) -> None:
        with self.lock:
            self.cache.clear()
            self.access_times.clear()

# 创建全局缓存实例
pdf_cache = SimpleCache(max_size=50)

class PDFFileLoader(BaseLoader):
    """
    PDF文件加载器
    """
    def __init__(self, max_pages: Optional[int] = None, thread_count: int = DEFAULT_MAX_WORKERS):
        """
        初始化PDF加载器
        
        Args:
            max_pages: 最大处理页数，None表示处理所有页
            thread_count: 并行处理线程数
        """
        self.max_pages = max_pages
        self.thread_count = thread_count
        self.timeout = DEFAULT_TIMEOUT
        self.memory_limit = DEFAULT_MEMORY_LIMIT
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载PDF文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                max_pages: 最大处理页数
                start_page: 开始处理的页码（从0开始）
                end_page: 结束处理的页码
                clean_text: 是否清理文本
                extract_images: 是否提取图片
                extract_ocr: 是否对图片进行OCR
                extract_links: 是否提取链接
                extract_bookmarks: 是否提取书签
                image_output_dir: 图片输出目录
                parallel: 是否并行处理
                timeout: 处理超时时间（秒）
                memory_limit: 内存限制（字节）
                streaming: 是否使用流式处理
            
        Returns:
            加载的文本内容
        """
        # 检查缓存
        cache_key = f"{path}_{hash(str(kwargs))}"
        cached_result = pdf_cache.get(cache_key)
        if cached_result:
            return cached_result
        
        max_pages = kwargs.get('max_pages', self.max_pages)
        start_page = kwargs.get('start_page', 0)
        end_page = kwargs.get('end_page', None)
        clean_text = kwargs.get('clean_text', True)
        extract_images = kwargs.get('extract_images', False)
        extract_ocr = kwargs.get('extract_ocr', False)
        extract_links = kwargs.get('extract_links', False)
        extract_bookmarks = kwargs.get('extract_bookmarks', False)
        image_output_dir = kwargs.get('image_output_dir', None)
        parallel = kwargs.get('parallel', False)
        timeout = kwargs.get('timeout', self.timeout)
        memory_limit = kwargs.get('memory_limit', self.memory_limit)
        streaming = kwargs.get('streaming', False)
        
        try:
            # 检查文件大小
            file_size = os.path.getsize(path) if os.path.exists(path) else 0
            if file_size > memory_limit / 2:
                # 文件过大，强制使用流式处理
                streaming = True
            
            if streaming:
                # 使用流式处理
                text = ''.join(self._stream_load(path, {
                    'max_pages': max_pages,
                    'start_page': start_page,
                    'end_page': end_page,
                    'clean_text': clean_text,
                    'extract_images': extract_images,
                    'extract_ocr': extract_ocr,
                    'extract_links': extract_links,
                    'extract_bookmarks': extract_bookmarks,
                    'image_output_dir': image_output_dir,
                    'parallel': parallel,
                    'timeout': timeout,
                    'memory_limit': memory_limit
                }))
            else:
                # 常规处理
                with open(path, 'rb') as f:
                    reader = PdfReader(f)
                    num_pages = len(reader.pages)
                    
                    # 确定处理范围
                    if end_page is None:
                        end_page = num_pages
                    if max_pages is not None:
                        end_page = min(start_page + max_pages, end_page)
                    
                    text = ''
                    
                    # 提取书签
                    if extract_bookmarks:
                        bookmarks = self._extract_bookmarks(reader)
                        if bookmarks:
                            text += f"[Bookmarks]\n{bookmarks}\n\n"
                    
                    # 处理页面
                    pages_to_process = list(range(start_page, min(end_page, num_pages)))
                    
                    if parallel and len(pages_to_process) > 1:
                        # 并行处理
                        page_texts = self._process_pages_parallel(reader, pages_to_process, {
                            'clean_text': clean_text,
                            'extract_images': extract_images,
                            'extract_ocr': extract_ocr,
                            'extract_links': extract_links,
                            'image_output_dir': image_output_dir
                        }, timeout)
                        
                        # 按页码顺序组合
                        for page_num in pages_to_process:
                            if page_num in page_texts:
                                text += page_texts[page_num]
                    else:
                        # 顺序处理
                        for page_num in pages_to_process:
                            # 检查内存使用
                            if self._check_memory_usage() > memory_limit:
                                # 内存不足，切换到流式处理
                                text += ''.join(self._stream_process_page(path, page_num, {
                                    'clean_text': clean_text,
                                    'extract_images': extract_images,
                                    'extract_ocr': extract_ocr,
                                    'extract_links': extract_links,
                                    'image_output_dir': image_output_dir
                                }))
                            else:
                                page_text = self._process_page(reader, page_num, {
                                    'clean_text': clean_text,
                                    'extract_images': extract_images,
                                    'extract_ocr': extract_ocr,
                                    'extract_links': extract_links,
                                    'image_output_dir': image_output_dir
                                })
                                text += page_text
                            
                            # 定期清理内存
                            if page_num % 10 == 0:
                                gc.collect()
                    
                    if clean_text:
                        text = text.strip()
            
            # 缓存结果
            if len(text) < 10 * 1024 * 1024:  # 只缓存小于10MB的结果
                pdf_cache.set(cache_key, text)
            
            return text
        except TimeoutError:
            raise Exception(f"Error loading PDF file {path}: Processing timed out")
        except Exception as e:
            raise Exception(f"Error loading PDF file {path}: {str(e)}")
    
    def _stream_load(self, path: str, options: Dict[str, Any]) -> Generator[str, None, None]:
        """
        流式加载PDF文件
        
        Args:
            path: 文件路径
            options: 处理选项
            
        Yields:
            部分文本内容
        """
        max_pages = options.get('max_pages')
        start_page = options.get('start_page', 0)
        end_page = options.get('end_page')
        extract_bookmarks = options.get('extract_bookmarks', False)
        
        # 提取书签（如果需要）
        if extract_bookmarks:
            with open(path, 'rb') as f:
                reader = PdfReader(f)
                bookmarks = self._extract_bookmarks(reader)
                if bookmarks:
                    yield f"[Bookmarks]\n{bookmarks}\n\n"
        
        # 流式处理页面
        with open(path, 'rb') as f:
            reader = PdfReader(f)
            num_pages = len(reader.pages)
            
            # 确定处理范围
            if end_page is None:
                end_page = num_pages
            if max_pages is not None:
                end_page = min(start_page + max_pages, end_page)
            
            # 处理页面
            for page_num in range(start_page, min(end_page, num_pages)):
                # 流式处理单个页面
                for chunk in self._stream_process_page(path, page_num, options):
                    yield chunk
                
                # 定期清理内存
                if page_num % 5 == 0:
                    gc.collect()
    
    def _stream_process_page(self, path: str, page_num: int, options: Dict[str, Any]) -> Generator[str, None, None]:
        """
        流式处理单个页面
        
        Args:
            path: 文件路径
            page_num: 页码
            options: 处理选项
            
        Yields:
            页面的部分文本内容
        """
        # 只加载单个页面
        with open(path, 'rb') as f:
            reader = PdfReader(f)
            if page_num < len(reader.pages):
                page = reader.pages[page_num]
                
                # 提取文本
                page_text = page.extract_text() or ''
                yield f"[Page {page_num + 1}]\n"
                yield page_text
                
                # 提取链接
                if options.get('extract_links', False):
                    links = self._extract_links(page)
                    if links:
                        yield f"\n\n[Links]\n{links}"
                
                # 提取图片
                if options.get('extract_images', False):
                    images = self._extract_images(page, page_num, options.get('image_output_dir'))
                    if images:
                        yield f"\n\n[Images]\n{images}"
                        
                        # OCR处理
                        if options.get('extract_ocr', False):
                            ocr_text = self._perform_ocr(images, options.get('image_output_dir'))
                            if ocr_text:
                                yield f"\n\n[OCR Text]\n{ocr_text}"
                
                yield "\n\n"
    
    def _process_pages_parallel(self, reader: PdfReader, page_numbers: List[int], options: Dict[str, Any], timeout: int) -> Dict[int, str]:
        """
        并行处理页面
        
        Args:
            reader: PDF阅读器
            page_numbers: 页码列表
            options: 处理选项
            timeout: 处理超时时间（秒）
            
        Returns:
            页码到页面文本的映射
        """
        results = {}
        
        # 计算每个页面的超时时间
        page_timeout = max(10, timeout // len(page_numbers)) if page_numbers else timeout
        
        with ThreadPoolExecutor(max_workers=min(self.thread_count, len(page_numbers))) as executor:
            future_to_page = {
                executor.submit(self._process_page, reader, page_num, options): page_num
                for page_num in page_numbers
            }
            
            for future in as_completed(future_to_page, timeout=timeout):
                page_num = future_to_page[future]
                try:
                    results[page_num] = future.result(timeout=page_timeout)
                except TimeoutError:
                    results[page_num] = f"[Page {page_num + 1}]\nError processing page: Timeout\n\n"
                except Exception as e:
                    results[page_num] = f"[Page {page_num + 1}]\nError processing page: {str(e)}\n\n"
        
        return results
    
    def _process_page(self, reader: PdfReader, page_num: int, options: Dict[str, Any]) -> str:
        """
        处理单个页面
        
        Args:
            reader: PDF阅读器
            page_num: 页码
            options: 处理选项
            
        Returns:
            页面文本
        """
        page = reader.pages[page_num]
        page_text = page.extract_text() or ''
        
        # 提取链接
        if options.get('extract_links', False):
            links = self._extract_links(page)
            if links:
                page_text += f"\n\n[Links]\n{links}"
        
        # 提取图片
        if options.get('extract_images', False):
            images = self._extract_images(page, page_num, options.get('image_output_dir'))
            if images:
                page_text += f"\n\n[Images]\n{images}"
                
                # OCR处理
                if options.get('extract_ocr', False):
                    ocr_text = self._perform_ocr(images, options.get('image_output_dir'))
                    if ocr_text:
                        page_text += f"\n\n[OCR Text]\n{ocr_text}"
        
        # 清理文本
        if options.get('clean_text', True):
            page_text = self._clean_text(page_text)
        
        return f"[Page {page_num + 1}]\n{page_text}\n\n"
    
    def _clean_text(self, text: str) -> str:
        """
        清理PDF提取的文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除首尾空白
        text = text.strip()
        # 移除PDF特定的乱码
        text = re.sub(r'[^\w\s.,!?-]', '', text)
        # 修复连字符断词
        text = re.sub(r'(\w)-(\w)', r'\1\2', text)
        return text
    
    def _extract_images(self, page, page_num: int, output_dir: Optional[str]) -> str:
        """
        提取图片
        
        Args:
            page: PDF页面
            page_num: 页码
            output_dir: 输出目录
            
        Returns:
            图片信息
        """
        images = []
        image_count = 0
        
        # 检查是否有图片
        if hasattr(page, 'images'):
            for image in page.images:
                image_count += 1
                image_info = f"Image {image_count}: {image.name}"
                
                # 保存图片
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                    image_path = os.path.join(output_dir, f"page_{page_num + 1}_image_{image_count}{os.path.splitext(image.name)[1]}")
                    try:
                        with open(image_path, 'wb') as f:
                            f.write(image.data)
                        image_info += f" (saved to {image_path})"
                    except Exception as e:
                        image_info += f" (error saving: {str(e)})"
                
                images.append(image_info)
        
        return '\n'.join(images)
    
    def _perform_ocr(self, images: str, output_dir: Optional[str]) -> str:
        """
        对图片进行OCR
        
        Args:
            images: 图片信息
            output_dir: 输出目录
            
        Returns:
            OCR文本
        """
        try:
            import pytesseract
            from PIL import Image
            
            ocr_texts = []
            
            # 从图片信息中提取保存的路径
            for line in images.split('\n'):
                if '(saved to ' in line:
                    image_path = line.split('(saved to ')[1].rstrip(')')
                    if os.path.exists(image_path):
                        try:
                            img = Image.open(image_path)
                            ocr_result = pytesseract.image_to_string(img)
                            if ocr_result.strip():
                                ocr_texts.append(f"From {os.path.basename(image_path)}:\n{ocr_result}")
                        except Exception as e:
                            ocr_texts.append(f"Error processing {os.path.basename(image_path)}: {str(e)}")
            
            return '\n\n'.join(ocr_texts)
        except ImportError:
            return "OCR requires pytesseract and PIL: pip install pytesseract Pillow"
        except Exception as e:
            return f"OCR error: {str(e)}"
    
    def _extract_links(self, page) -> str:
        """
        提取链接
        
        Args:
            page: PDF页面
            
        Returns:
            链接信息
        """
        links = []
        link_count = 0
        
        # 检查是否有链接
        if hasattr(page, 'annotations'):
            for annot in page.annotations:
                if hasattr(annot, 'url') and annot.url:
                    link_count += 1
                    links.append(f"Link {link_count}: {annot.url}")
        
        return '\n'.join(links)
    
    def _extract_bookmarks(self, reader: PdfReader) -> str:
        """
        提取书签
        
        Args:
            reader: PDF阅读器
            
        Returns:
            书签信息
        """
        bookmarks = []
        
        def _process_bookmark(bookmark, level=0):
            if isinstance(bookmark, list):
                for item in bookmark:
                    _process_bookmark(item, level)
            elif isinstance(bookmark, dict):
                title = bookmark.get('title', 'Untitled')
                page = bookmark.get('page', -1) + 1  # 转换为从1开始的页码
                bookmarks.append('  ' * level + f"{title} (Page {page})")
                if 'children' in bookmark:
                    _process_bookmark(bookmark['children'], level + 1)
        
        try:
            if reader.outline:
                _process_bookmark(reader.outline)
        except Exception as e:
            bookmarks.append(f"Error extracting bookmarks: {str(e)}")
        
        return '\n'.join(bookmarks)
    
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
            # 如果没有psutil，返回一个保守的估计
            return 0
    
    def _estimate_memory_usage(self, path: str) -> int:
        """
        估计处理PDF所需的内存
        
        Args:
            path: 文件路径
            
        Returns:
            估计的内存使用量（字节）
        """
        file_size = os.path.getsize(path) if os.path.exists(path) else 0
        # 保守估计：PDF处理需要文件大小的5-10倍内存
        return file_size * 8

class AdvancedPDFLoader(BaseLoader):
    """
    高级PDF加载器，使用pdfplumber进行更精确的文本提取
    """
    def __init__(self, max_pages: Optional[int] = None, thread_count: int = DEFAULT_MAX_WORKERS):
        """
        初始化高级PDF加载器
        
        Args:
            max_pages: 最大处理页数，None表示处理所有页
            thread_count: 并行处理线程数
        """
        try:
            import pdfplumber
            self.pdfplumber = pdfplumber
        except ImportError:
            raise ImportError("Please install pdfplumber: pip install pdfplumber")
        self.max_pages = max_pages
        self.thread_count = thread_count
        self.timeout = DEFAULT_TIMEOUT
        self.memory_limit = DEFAULT_MEMORY_LIMIT
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载PDF文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                max_pages: 最大处理页数
                start_page: 开始处理的页码（从0开始）
                end_page: 结束处理的页码
                clean_text: 是否清理文本
                extract_tables: 是否提取表格
                extract_images: 是否提取图片
                extract_ocr: 是否对图片进行OCR
                extract_links: 是否提取链接
                extract_bookmarks: 是否提取书签
                image_output_dir: 图片输出目录
                parallel: 是否并行处理
                timeout: 处理超时时间（秒）
                memory_limit: 内存限制（字节）
                streaming: 是否使用流式处理
            
        Returns:
            加载的文本内容
        """
        # 检查缓存
        cache_key = f"advanced_{path}_{hash(str(kwargs))}"
        cached_result = pdf_cache.get(cache_key)
        if cached_result:
            return cached_result
        
        max_pages = kwargs.get('max_pages', self.max_pages)
        start_page = kwargs.get('start_page', 0)
        end_page = kwargs.get('end_page', None)
        clean_text = kwargs.get('clean_text', True)
        extract_tables = kwargs.get('extract_tables', False)
        extract_images = kwargs.get('extract_images', False)
        extract_ocr = kwargs.get('extract_ocr', False)
        extract_links = kwargs.get('extract_links', False)
        extract_bookmarks = kwargs.get('extract_bookmarks', False)
        image_output_dir = kwargs.get('image_output_dir', None)
        parallel = kwargs.get('parallel', False)
        timeout = kwargs.get('timeout', self.timeout)
        memory_limit = kwargs.get('memory_limit', self.memory_limit)
        streaming = kwargs.get('streaming', False)
        
        # 检查文件大小
        file_size = os.path.getsize(path) if os.path.exists(path) else 0
        if file_size > memory_limit / 2:
            # 文件过大，强制使用流式处理
            streaming = True
        
        try:
            if streaming:
                # 使用流式处理
                text = ''.join(self._stream_load(path, {
                    'max_pages': max_pages,
                    'start_page': start_page,
                    'end_page': end_page,
                    'clean_text': clean_text,
                    'extract_tables': extract_tables,
                    'extract_images': extract_images,
                    'extract_ocr': extract_ocr,
                    'extract_links': extract_links,
                    'extract_bookmarks': extract_bookmarks,
                    'image_output_dir': image_output_dir,
                    'parallel': parallel,
                    'timeout': timeout,
                    'memory_limit': memory_limit
                }))
            else:
                # 常规处理
                with self.pdfplumber.open(path) as pdf:
                    num_pages = len(pdf.pages)
                    
                    # 确定处理范围
                    if end_page is None:
                        end_page = num_pages
                    if max_pages is not None:
                        end_page = min(start_page + max_pages, end_page)
                    
                    text = ''
                    
                    # 处理页面
                    pages_to_process = list(range(start_page, min(end_page, num_pages)))
                    
                    if parallel and len(pages_to_process) > 1:
                        # 并行处理
                        page_texts = self._process_pages_parallel(pdf, pages_to_process, {
                            'clean_text': clean_text,
                            'extract_tables': extract_tables,
                            'extract_images': extract_images,
                            'extract_ocr': extract_ocr,
                            'extract_links': extract_links,
                            'image_output_dir': image_output_dir
                        }, timeout)
                        
                        # 按页码顺序组合
                        for page_num in pages_to_process:
                            if page_num in page_texts:
                                text += page_texts[page_num]
                    else:
                        # 顺序处理
                        for page_num in pages_to_process:
                            # 检查内存使用
                            if self._check_memory_usage() > memory_limit:
                                # 内存不足，切换到流式处理
                                text += ''.join(self._stream_process_page(path, page_num, {
                                    'clean_text': clean_text,
                                    'extract_tables': extract_tables,
                                    'extract_images': extract_images,
                                    'extract_ocr': extract_ocr,
                                    'extract_links': extract_links,
                                    'image_output_dir': image_output_dir
                                }))
                            else:
                                page_text = self._process_page(pdf, page_num, {
                                    'clean_text': clean_text,
                                    'extract_tables': extract_tables,
                                    'extract_images': extract_images,
                                    'extract_ocr': extract_ocr,
                                    'extract_links': extract_links,
                                    'image_output_dir': image_output_dir
                                })
                                text += page_text
                            
                            # 定期清理内存
                            if page_num % 10 == 0:
                                gc.collect()
                    
                    if clean_text:
                        text = text.strip()
            
            # 缓存结果
            if len(text) < 10 * 1024 * 1024:  # 只缓存小于10MB的结果
                pdf_cache.set(cache_key, text)
            
            return text
        except TimeoutError:
            raise Exception(f"Error loading PDF file {path}: Processing timed out")
        except Exception as e:
            raise Exception(f"Error loading PDF file {path}: {str(e)}")
    
    def _process_pages_parallel(self, pdf, page_numbers: List[int], options: Dict[str, Any], timeout: int) -> Dict[int, str]:
        """
        并行处理页面
        
        Args:
            pdf: pdfplumber PDF对象
            page_numbers: 页码列表
            options: 处理选项
            timeout: 处理超时时间（秒）
            
        Returns:
            页码到页面文本的映射
        """
        results = {}
        
        # 计算每个页面的超时时间
        page_timeout = max(10, timeout // len(page_numbers)) if page_numbers else timeout
        
        with ThreadPoolExecutor(max_workers=min(self.thread_count, len(page_numbers))) as executor:
            future_to_page = {
                executor.submit(self._process_page, pdf, page_num, options): page_num
                for page_num in page_numbers
            }
            
            for future in as_completed(future_to_page, timeout=timeout):
                page_num = future_to_page[future]
                try:
                    results[page_num] = future.result(timeout=page_timeout)
                except TimeoutError:
                    results[page_num] = f"[Page {page_num + 1}]\nError processing page: Timeout\n\n"
                except Exception as e:
                    results[page_num] = f"[Page {page_num + 1}]\nError processing page: {str(e)}\n\n"
        
        return results
    
    def _stream_load(self, path: str, options: Dict[str, Any]) -> Generator[str, None, None]:
        """
        流式加载PDF文件
        
        Args:
            path: 文件路径
            options: 处理选项
            
        Yields:
            部分文本内容
        """
        max_pages = options.get('max_pages')
        start_page = options.get('start_page', 0)
        end_page = options.get('end_page')
        
        # 流式处理页面
        with self.pdfplumber.open(path) as pdf:
            num_pages = len(pdf.pages)
            
            # 确定处理范围
            if end_page is None:
                end_page = num_pages
            if max_pages is not None:
                end_page = min(start_page + max_pages, end_page)
            
            # 处理页面
            for page_num in range(start_page, min(end_page, num_pages)):
                # 流式处理单个页面
                for chunk in self._stream_process_page(path, page_num, options):
                    yield chunk
                
                # 定期清理内存
                if page_num % 5 == 0:
                    gc.collect()
    
    def _stream_process_page(self, path: str, page_num: int, options: Dict[str, Any]) -> Generator[str, None, None]:
        """
        流式处理单个页面
        
        Args:
            path: 文件路径
            page_num: 页码
            options: 处理选项
            
        Yields:
            页面的部分文本内容
        """
        # 只加载单个页面
        with self.pdfplumber.open(path) as pdf:
            if page_num < len(pdf.pages):
                page = pdf.pages[page_num]
                
                # 提取文本
                page_text = page.extract_text() or ''
                yield f"[Page {page_num + 1}]\n"
                yield page_text
                
                # 提取表格
                if options.get('extract_tables', False):
                    tables = page.extract_tables()
                    if tables:
                        table_text = self._extract_tables(tables)
                        if table_text:
                            yield f"\n\n[Tables]\n{table_text}"
                
                # 提取链接
                if options.get('extract_links', False):
                    links = self._extract_links(page)
                    if links:
                        yield f"\n\n[Links]\n{links}"
                
                # 提取图片
                if options.get('extract_images', False):
                    images = self._extract_images(page, page_num, options.get('image_output_dir'))
                    if images:
                        yield f"\n\n[Images]\n{images}"
                        
                        # OCR处理
                        if options.get('extract_ocr', False):
                            ocr_text = self._perform_ocr(images, options.get('image_output_dir'))
                            if ocr_text:
                                yield f"\n\n[OCR Text]\n{ocr_text}"
                
                yield "\n\n"
    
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
            # 如果没有psutil，返回一个保守的估计
            return 0
    
    def _process_page(self, pdf, page_num: int, options: Dict[str, Any]) -> str:
        """
        处理单个页面
        
        Args:
            pdf: pdfplumber PDF对象
            page_num: 页码
            options: 处理选项
            
        Returns:
            页面文本
        """
        page = pdf.pages[page_num]
        page_text = page.extract_text() or ''
        
        # 提取表格
        if options.get('extract_tables', False):
            tables = page.extract_tables()
            if tables:
                table_text = self._extract_tables(tables)
                page_text += f"\n\n[Tables]\n{table_text}"
        
        # 提取链接
        if options.get('extract_links', False):
            links = self._extract_links(page)
            if links:
                page_text += f"\n\n[Links]\n{links}"
        
        # 提取图片
        if options.get('extract_images', False):
            images = self._extract_images(page, page_num, options.get('image_output_dir'))
            if images:
                page_text += f"\n\n[Images]\n{images}"
                
                # OCR处理
                if options.get('extract_ocr', False):
                    ocr_text = self._perform_ocr(images, options.get('image_output_dir'))
                    if ocr_text:
                        page_text += f"\n\n[OCR Text]\n{ocr_text}"
        
        # 清理文本
        if options.get('clean_text', True):
            page_text = self._clean_text(page_text)
        
        return f"[Page {page_num + 1}]\n{page_text}\n\n"
    
    def _clean_text(self, text: str) -> str:
        """
        清理PDF提取的文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除首尾空白
        text = text.strip()
        # 修复连字符断词
        text = re.sub(r'(\w)-(\w)', r'\1\2', text)
        return text
    
    def _extract_tables(self, tables) -> str:
        """
        提取表格内容
        
        Args:
            tables: 表格数据
            
        Returns:
            提取的表格文本
        """
        table_text = ''
        for i, table in enumerate(tables):
            table_text += f"Table {i + 1}:\n"
            for row in table:
                row_text = ' | '.join([str(cell) if cell else '' for cell in row])
                table_text += row_text + '\n'
            table_text += '\n'
        return table_text
    
    def _extract_images(self, page, page_num: int, output_dir: Optional[str]) -> str:
        """
        提取图片
        
        Args:
            page: pdfplumber页面对象
            page_num: 页码
            output_dir: 输出目录
            
        Returns:
            图片信息
        """
        images = []
        image_count = 0
        
        try:
            # 使用pdfplumber提取图片
            for img in page.images:
                image_count += 1
                image_info = f"Image {image_count}: {img.get('name', 'unnamed')}"
                
                # 保存图片
                if output_dir:
                    os.makedirs(output_dir, exist_ok=True)
                    image_path = os.path.join(output_dir, f"page_{page_num + 1}_image_{image_count}.png")
                    try:
                        # 尝试提取图片数据
                        img_data = img.get('stream')
                        if img_data:
                            with open(image_path, 'wb') as f:
                                f.write(img_data.get_data())
                            image_info += f" (saved to {image_path})"
                    except Exception as e:
                        image_info += f" (error saving: {str(e)})"
                
                images.append(image_info)
        except Exception as e:
            images.append(f"Error extracting images: {str(e)}")
        
        return '\n'.join(images)
    
    def _perform_ocr(self, images: str, output_dir: Optional[str]) -> str:
        """
        对图片进行OCR
        
        Args:
            images: 图片信息
            output_dir: 输出目录
            
        Returns:
            OCR文本
        """
        try:
            import pytesseract
            from PIL import Image
            
            ocr_texts = []
            
            # 从图片信息中提取保存的路径
            for line in images.split('\n'):
                if '(saved to ' in line:
                    image_path = line.split('(saved to ')[1].rstrip(')')
                    if os.path.exists(image_path):
                        try:
                            img = Image.open(image_path)
                            ocr_result = pytesseract.image_to_string(img)
                            if ocr_result.strip():
                                ocr_texts.append(f"From {os.path.basename(image_path)}:\n{ocr_result}")
                        except Exception as e:
                            ocr_texts.append(f"Error processing {os.path.basename(image_path)}: {str(e)}")
            
            return '\n\n'.join(ocr_texts)
        except ImportError:
            return "OCR requires pytesseract and PIL: pip install pytesseract Pillow"
        except Exception as e:
            return f"OCR error: {str(e)}"
    
    def _extract_links(self, page) -> str:
        """
        提取链接
        
        Args:
            page: pdfplumber页面对象
            
        Returns:
            链接信息
        """
        links = []
        link_count = 0
        
        try:
            # 使用pdfplumber提取链接
            for annot in page.annots:
                if annot.get('uri'):
                    link_count += 1
                    links.append(f"Link {link_count}: {annot['uri']}")
        except Exception as e:
            links.append(f"Error extracting links: {str(e)}")
        
        return '\n'.join(links)

class UnstructuredPDFLoader(BaseLoader):
    """
    使用unstructured库的PDF加载器
    """
    def __init__(self, max_pages: Optional[int] = None, thread_count: int = DEFAULT_MAX_WORKERS):
        """
        初始化unstructured PDF加载器
        
        Args:
            max_pages: 最大处理页数，None表示处理所有页
            thread_count: 并行处理线程数
        """
        if not _UnstructuredLoader:
            raise ImportError("Please install unstructured: pip install unstructured[pdf]")
        self.max_pages = max_pages
        self.thread_count = thread_count
        self.timeout = DEFAULT_TIMEOUT
        self.memory_limit = DEFAULT_MEMORY_LIMIT
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载PDF文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                max_pages: 最大处理页数
                start_page: 开始处理的页码（从0开始）
                end_page: 结束处理的页码
                clean_text: 是否清理文本
                extract_images: 是否提取图片
                extract_tables: 是否提取表格
                strategy: 提取策略 ('fast', 'hi_res', 'ocr_only')
                timeout: 处理超时时间（秒）
                memory_limit: 内存限制（字节）
                streaming: 是否使用流式处理
            
        Returns:
            加载的文本内容
        """
        # 检查缓存
        cache_key = f"unstructured_{path}_{hash(str(kwargs))}"
        cached_result = pdf_cache.get(cache_key)
        if cached_result:
            return cached_result
        
        max_pages = kwargs.get('max_pages', self.max_pages)
        start_page = kwargs.get('start_page', 0)
        end_page = kwargs.get('end_page', None)
        clean_text = kwargs.get('clean_text', True)
        extract_images = kwargs.get('extract_images', False)
        extract_tables = kwargs.get('extract_tables', True)
        strategy = kwargs.get('strategy', 'hi_res')
        timeout = kwargs.get('timeout', self.timeout)
        memory_limit = kwargs.get('memory_limit', self.memory_limit)
        streaming = kwargs.get('streaming', False)
        
        try:
            # 检查文件大小
            file_size = os.path.getsize(path) if os.path.exists(path) else 0
            if file_size > memory_limit / 2:
                # 文件过大，强制使用流式处理
                streaming = True
            
            if streaming:
                # 使用流式处理
                text = ''.join(self._stream_load(path, {
                    'max_pages': max_pages,
                    'start_page': start_page,
                    'end_page': end_page,
                    'clean_text': clean_text,
                    'extract_images': extract_images,
                    'extract_tables': extract_tables,
                    'strategy': strategy
                }))
            else:
                # 常规处理
                # 使用unstructured partition_pdf
                elements = partition_pdf(
                    filename=path,
                    strategy=strategy,
                    extract_images_in_pdf=extract_images,
                    extract_tables=extract_tables,
                    page_start=start_page + 1,  # unstructured使用1-based页码
                    page_end=end_page if end_page is not None else None
                )
                
                # 处理元素
                text = ''
                element_count = 0
                
                for element in elements:
                    # 检查内存使用
                    if self._check_memory_usage() > memory_limit:
                        # 内存不足，切换到流式处理
                        text += ''.join(self._stream_load(path, {
                            'max_pages': max_pages,
                            'start_page': start_page,
                            'end_page': end_page,
                            'clean_text': clean_text,
                            'extract_images': extract_images,
                            'extract_tables': extract_tables,
                            'strategy': strategy
                        }))
                        break
                    
                    if max_pages is not None and element_count >= max_pages * 10:  # 每页大约10个元素
                        break
                    
                    element_text = str(element)
                    if element_text.strip():
                        if hasattr(element, 'category'):
                            text += f"[{element.category.capitalize()}]\n"
                        text += f"{element_text}\n\n"
                        element_count += 1
                    
                    # 定期清理内存
                    if element_count % 50 == 0:
                        gc.collect()
                
                if clean_text:
                    text = self._clean_text(text)
            
            # 缓存结果
            if len(text) < 10 * 1024 * 1024:  # 只缓存小于10MB的结果
                pdf_cache.set(cache_key, text)
            
            return text
        except TimeoutError:
            raise Exception(f"Error loading PDF file {path}: Processing timed out")
        except Exception as e:
            raise Exception(f"Error loading PDF file with unstructured {path}: {str(e)}")
    
    def _stream_load(self, path: str, options: Dict[str, Any]) -> Generator[str, None, None]:
        """
        流式加载PDF文件
        
        Args:
            path: 文件路径
            options: 处理选项
            
        Yields:
            部分文本内容
        """
        max_pages = options.get('max_pages')
        start_page = options.get('start_page', 0)
        end_page = options.get('end_page', None)
        clean_text = options.get('clean_text', True)
        extract_images = options.get('extract_images', False)
        extract_tables = options.get('extract_tables', True)
        strategy = options.get('strategy', 'hi_res')
        
        # 使用unstructured partition_pdf
        elements = partition_pdf(
            filename=path,
            strategy=strategy,
            extract_images_in_pdf=extract_images,
            extract_tables=extract_tables,
            page_start=start_page + 1,  # unstructured使用1-based页码
            page_end=end_page if end_page is not None else None
        )
        
        # 流式处理元素
        element_count = 0
        
        for element in elements:
            if max_pages is not None and element_count >= max_pages * 10:  # 每页大约10个元素
                break
            
            element_text = str(element)
            if element_text.strip():
                if hasattr(element, 'category'):
                    yield f"[{element.category.capitalize()}]\n"
                yield f"{element_text}\n\n"
                element_count += 1
            
            # 定期清理内存
            if element_count % 25 == 0:
                gc.collect()
    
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
            # 如果没有psutil，返回一个保守的估计
            return 0

class LLMEnhancedPDFLoader(BaseLoader):
    """
    使用大模型增强的PDF加载器
    """
    def __init__(self, max_pages: Optional[int] = None, api_key: Optional[str] = None, model: str = "gpt-4"):
        """
        初始化大模型增强PDF加载器
        
        Args:
            max_pages: 最大处理页数，None表示处理所有页
            api_key: 大模型API密钥
            model: 使用的大模型
        """
        if not _LLMSupport:
            raise ImportError("Please install openai: pip install openai")
        
        self.max_pages = max_pages
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.model = model
        self.timeout = DEFAULT_TIMEOUT
        self.memory_limit = DEFAULT_MEMORY_LIMIT
        
        if not self.api_key:
            raise ValueError("API key is required for LLMEnhancedPDFLoader")
        
        # 设置API密钥
        openai.api_key = self.api_key
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载PDF文件并使用大模型增强
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                max_pages: 最大处理页数
                start_page: 开始处理的页码（从0开始）
                end_page: 结束处理的页码
                clean_text: 是否清理文本
                summarize: 是否生成摘要
                extract_key_points: 是否提取关键点
                extract_tables: 是否提取表格
                timeout: 处理超时时间（秒）
                memory_limit: 内存限制（字节）
                streaming: 是否使用流式处理
            
        Returns:
            加载的文本内容
        """
        # 检查缓存
        cache_key = f"llm_{path}_{hash(str(kwargs))}"
        cached_result = pdf_cache.get(cache_key)
        if cached_result:
            return cached_result
        
        max_pages = kwargs.get('max_pages', self.max_pages)
        start_page = kwargs.get('start_page', 0)
        end_page = kwargs.get('end_page', None)
        clean_text = kwargs.get('clean_text', True)
        summarize = kwargs.get('summarize', True)
        extract_key_points = kwargs.get('extract_key_points', True)
        extract_tables = kwargs.get('extract_tables', True)
        timeout = kwargs.get('timeout', self.timeout)
        memory_limit = kwargs.get('memory_limit', self.memory_limit)
        streaming = kwargs.get('streaming', False)
        
        try:
            # 检查文件大小
            file_size = os.path.getsize(path) if os.path.exists(path) else 0
            if file_size > memory_limit / 2:
                # 文件过大，强制使用流式处理
                streaming = True
            
            # 首先使用PyPDF2提取文本
            with open(path, 'rb') as f:
                reader = PdfReader(f)
                num_pages = len(reader.pages)
                
                # 确定处理范围
                if end_page is None:
                    end_page = num_pages
                if max_pages is not None:
                    end_page = min(start_page + max_pages, end_page)
                
                # 提取文本
                pdf_text = ''
                for page_num in range(start_page, min(end_page, num_pages)):
                    # 检查内存使用
                    if self._check_memory_usage() > memory_limit:
                        # 内存不足，使用流式处理
                        pdf_text += ''.join(self._stream_extract_page(path, page_num))
                    else:
                        page = reader.pages[page_num]
                        page_text = page.extract_text() or ''
                        pdf_text += f"[Page {page_num + 1}]\n{page_text}\n\n"
                    
                    # 定期清理内存
                    if page_num % 10 == 0:
                        gc.collect()
            
            # 使用大模型处理
            enhanced_text = self._enhance_with_llm(pdf_text, {
                'summarize': summarize,
                'extract_key_points': extract_key_points,
                'extract_tables': extract_tables
            }, timeout)
            
            if clean_text:
                enhanced_text = self._clean_text(enhanced_text)
            
            # 缓存结果
            if len(enhanced_text) < 10 * 1024 * 1024:  # 只缓存小于10MB的结果
                pdf_cache.set(cache_key, enhanced_text)
            
            return enhanced_text
        except TimeoutError:
            raise Exception(f"Error loading PDF file {path}: Processing timed out")
        except Exception as e:
            raise Exception(f"Error loading PDF file with LLM {path}: {str(e)}")
    
    def _enhance_with_llm(self, text: str, options: Dict[str, bool], timeout: int) -> str:
        """
        使用大模型增强文本
        
        Args:
            text: 原始文本
            options: 增强选项
            timeout: 处理超时时间（秒）
            
        Returns:
            增强后的文本
        """
        try:
            # 限制输入长度，避免超过模型限制
            max_input_length = 40000
            if len(text) > max_input_length:
                text = text[:max_input_length] + "\n[TRUNCATED: Content exceeds max length]"
            
            # 构建提示
            prompt = "You are an expert document analyzer. Please process the following PDF content:\n\n"
            
            if options.get('summarize', True):
                prompt += "1. Provide a comprehensive summary of the document.\n"
            
            if options.get('extract_key_points', True):
                prompt += "2. Extract the key points and important information.\n"
            
            if options.get('extract_tables', True):
                prompt += "3. Identify and extract any table data.\n"
            
            prompt += "\nDocument content:\n" + text
            
            # 调用大模型
            response = openai.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a helpful assistant that analyzes documents."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=2000,
                timeout=timeout
            )
            
            return response.choices[0].message.content
        except TimeoutError:
            # 如果大模型调用超时，返回原始文本
            return f"[LLM Processing Failed: Timeout]\n\n{text}"
        except Exception as e:
            # 如果大模型调用失败，返回原始文本
            return f"[LLM Processing Failed: {str(e)}]\n\n{text}"
    
    def _stream_extract_page(self, path: str, page_num: int) -> Generator[str, None, None]:
        """
        流式提取单个页面的文本
        
        Args:
            path: 文件路径
            page_num: 页码
            
        Yields:
            页面的文本内容
        """
        with open(path, 'rb') as f:
            reader = PdfReader(f)
            if page_num < len(reader.pages):
                page = reader.pages[page_num]
                page_text = page.extract_text() or ''
                yield f"[Page {page_num + 1}]\n{page_text}\n\n"
    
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
            # 如果没有psutil，返回一个保守的估计
            return 0
    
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
LoaderFactory.register_loader('pdf', PDFFileLoader)
LoaderFactory.register_loader('pdf_basic', PDFFileLoader)
LoaderFactory.register_loader('pdf_advanced', AdvancedPDFLoader)
LoaderFactory.register_loader('pdf_unstructured', UnstructuredPDFLoader)
LoaderFactory.register_loader('pdf_llm', LLMEnhancedPDFLoader)


# 工具函数
def get_pdf_loader(loader_type: str = 'basic', **kwargs) -> BaseLoader:
    """
    获取PDF加载器
    
    Args:
        loader_type: 加载器类型 ('basic', 'advanced', 'unstructured', 'llm')
        **kwargs: 加载器参数
        
    Returns:
        PDF加载器实例
    """
    loader_map = {
        'basic': PDFFileLoader,
        'advanced': AdvancedPDFLoader,
        'unstructured': UnstructuredPDFLoader,
        'llm': LLMEnhancedPDFLoader
    }
    
    if loader_type not in loader_map:
        raise ValueError(f"Invalid loader_type: {loader_type}. Supported types: {list(loader_map.keys())}")
    
    return loader_map[loader_type](**kwargs)


def load_pdf(path: str, loader_type: str = 'basic', **kwargs) -> str:
    """
    加载PDF文件
    
    Args:
        path: 文件路径
        loader_type: 加载器类型 ('basic', 'advanced', 'unstructured', 'llm')
        **kwargs: 加载参数
        
    Returns:
        加载的文本内容
    """
    loader = get_pdf_loader(loader_type, **kwargs)
    return loader.load(path, **kwargs)
