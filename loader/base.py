from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional

class BaseLoader(ABC):
    """
    加载器基类
    """
    @abstractmethod
    def load(self, path: str, **kwargs) -> str:
        """
        加载文件内容
        
        Args:
            path: 文件路径或URL
            **kwargs: 额外参数
            
        Returns:
            加载的文本内容
        """
        pass
    
    def load_batch(self, paths: List[str], **kwargs) -> Dict[str, str]:
        """
        批量加载文件
        
        Args:
            paths: 文件路径或URL列表
            **kwargs: 额外参数
            
        Returns:
            字典，键为文件路径，值为加载的文本内容
        """
        results = {}
        for path in paths:
            try:
                results[path] = self.load(path, **kwargs)
            except Exception as e:
                results[path] = f"Error loading file: {str(e)}"
        return results

class LoaderFactory:
    """
    加载器工厂类
    """
    _loaders = {}
    
    @classmethod
    def register_loader(cls, extension: str, loader_class):
        """
        注册加载器
        
        Args:
            extension: 文件扩展名
            loader_class: 加载器类
        """
        cls._loaders[extension.lower()] = loader_class
    
    @classmethod
    def get_loader(cls, file_path: str, loader_type: Optional[str] = None) -> BaseLoader:
        """
        获取加载器
        
        Args:
            file_path: 文件路径或URL
            loader_type: 加载器类型，对于PDF文件，可以指定为'basic'或'advanced'
            
        Returns:
            适合该文件的加载器实例
            
        Raises:
            ValueError: 不支持的文件类型
        """
        # 检查是否为URL
        if file_path.startswith(('http://', 'https://')):
            from .web_loaders import WebLoader
            return WebLoader()
        
        # 获取文件扩展名
        ext = file_path.split('.')[-1].lower() if '.' in file_path else ''
        
        # 尝试从注册的加载器中获取
        if ext in cls._loaders and loader_type is None:
            return cls._loaders[ext]()
        
        # 默认处理
        if ext in ['txt', 'text']:
            from .text_loaders import TextLoader
            return TextLoader()
        elif ext == 'pdf':
            if loader_type == 'advanced':
                from .pdf_loaders import AdvancedPDFLoader
                return AdvancedPDFLoader()
            elif loader_type == 'unstructured':
                from .pdf_loaders import UnstructuredPDFLoader
                return UnstructuredPDFLoader()
            elif loader_type == 'llm':
                from .pdf_loaders import LLMEnhancedPDFLoader
                return LLMEnhancedPDFLoader()
            else:
                from .pdf_loaders import PDFFileLoader
                return PDFFileLoader()
        elif ext in ['docx', 'doc']:
            from .word_loaders import WordLoader
            return WordLoader()
        elif ext in ['md', 'markdown']:
            from .text_loaders import MarkdownLoader
            return MarkdownLoader()
        elif ext == 'csv':
            from .data_loaders import CSVLoader
            return CSVLoader()
        elif ext == 'json':
            from .data_loaders import JSONLoader
            return JSONLoader()
        elif ext in ['xls', 'xlsx']:
            from .data_loaders import ExcelLoader
            return ExcelLoader()
        elif ext in ['ppt', 'pptx']:
            from .ppt_loaders import PPTLoader
            return PPTLoader()
        elif ext in ['html', 'htm']:
            from .web_loaders import HTMLLoader
            return HTMLLoader()
        elif ext == 'xml':
            from .data_loaders import XMLLoader
            return XMLLoader()
        else:
            raise ValueError(f"Unsupported file type: {ext}")

def load_file(path: str, **kwargs) -> str:
    """
    加载文件内容
    
    Args:
        path: 文件路径或URL
        **kwargs: 额外参数
            loader_type: 加载器类型，对于PDF文件，可以指定为'basic'、'advanced'、'unstructured'或'llm'
        
    Returns:
        加载的文本内容
    """
    loader_type = kwargs.pop('loader_type', None)
    loader = LoaderFactory.get_loader(path, loader_type)
    return loader.load(path, **kwargs)

def load_batch(paths: List[str], **kwargs) -> Dict[str, str]:
    """
    批量加载文件
    
    Args:
        paths: 文件路径或URL列表
        **kwargs: 额外参数
        
    Returns:
        字典，键为文件路径，值为加载的文本内容
    """
    results = {}
    for path in paths:
        try:
            results[path] = load_file(path, **kwargs)
        except Exception as e:
            results[path] = f"Error loading file: {str(e)}"
    return results
