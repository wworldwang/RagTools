from .base import BaseLoader
import os
import re
from typing import Optional

class TextLoader(BaseLoader):
    """
    文本文件加载器
    """
    def __init__(self, encoding: str = 'utf-8', errors: str = 'ignore'):
        """
        初始化文本加载器
        
        Args:
            encoding: 文件编码
            errors: 编码错误处理方式
        """
        self.encoding = encoding
        self.errors = errors
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载文本文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                encoding: 文件编码
                errors: 编码错误处理方式
                clean_text: 是否清理文本
            
        Returns:
            加载的文本内容
        """
        encoding = kwargs.get('encoding', self.encoding)
        errors = kwargs.get('errors', self.errors)
        clean_text = kwargs.get('clean_text', True)
        
        try:
            with open(path, 'r', encoding=encoding, errors=errors) as f:
                text = f.read()
            
            if clean_text:
                text = self._clean_text(text)
            
            return text
        except Exception as e:
            raise Exception(f"Error loading text file {path}: {str(e)}")
    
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

class MarkdownLoader(BaseLoader):
    """
    Markdown文件加载器
    """
    def __init__(self, encoding: str = 'utf-8', errors: str = 'ignore'):
        """
        初始化Markdown加载器
        
        Args:
            encoding: 文件编码
            errors: 编码错误处理方式
        """
        self.encoding = encoding
        self.errors = errors
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载Markdown文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                encoding: 文件编码
                errors: 编码错误处理方式
                remove_frontmatter: 是否移除前置元数据
                remove_markdown: 是否移除Markdown标记
            
        Returns:
            加载的文本内容
        """
        encoding = kwargs.get('encoding', self.encoding)
        errors = kwargs.get('errors', self.errors)
        remove_frontmatter = kwargs.get('remove_frontmatter', True)
        remove_markdown = kwargs.get('remove_markdown', False)
        
        try:
            with open(path, 'r', encoding=encoding, errors=errors) as f:
                text = f.read()
            
            if remove_frontmatter:
                text = self._remove_frontmatter(text)
            
            if remove_markdown:
                text = self._remove_markdown(text)
            
            return text
        except Exception as e:
            raise Exception(f"Error loading markdown file {path}: {str(e)}")
    
    def _remove_frontmatter(self, text: str) -> str:
        """
        移除Markdown前置元数据
        
        Args:
            text: 原始文本
            
        Returns:
            移除前置元数据后的文本
        """
        if text.startswith('---'):
            parts = text.split('---', 2)
            if len(parts) >= 3:
                return parts[2].strip()
        return text
    
    def _remove_markdown(self, text: str) -> str:
        """
        移除Markdown标记
        
        Args:
            text: 原始文本
            
        Returns:
            移除Markdown标记后的文本
        """
        # 移除标题标记
        text = re.sub(r'^#{1,6}\s+', '', text, flags=re.MULTILINE)
        # 移除粗体和斜体
        text = re.sub(r'\*{1,3}(.*?)\*{1,3}', r'\1', text)
        text = re.sub(r'_{1,3}(.*?)_{1,3}', r'\1', text)
        # 移除代码块
        text = re.sub(r'```[\s\S]*?```', '', text)
        # 移除内联代码
        text = re.sub(r'`(.*?)`', r'\1', text)
        # 移除链接
        text = re.sub(r'\[(.*?)\]\(.*?\)', r'\1', text)
        # 移除图片
        text = re.sub(r'!\[(.*?)\]\(.*?\)', r'\1', text)
        # 移除列表标记
        text = re.sub(r'^[\*\-+]\s+', '', text, flags=re.MULTILINE)
        text = re.sub(r'^\d+\.\s+', '', text, flags=re.MULTILINE)
        # 移除引用标记
        text = re.sub(r'^>\s+', '', text, flags=re.MULTILINE)
        # 移除分隔线
        text = re.sub(r'^[-_*]{3,}$', '', text, flags=re.MULTILINE)
        # 清理空白
        text = re.sub(r'\s+', ' ', text)
        text = text.strip()
        return text

# 注册加载器
from .base import LoaderFactory
LoaderFactory.register_loader('txt', TextLoader)
LoaderFactory.register_loader('text', TextLoader)
LoaderFactory.register_loader('md', MarkdownLoader)
LoaderFactory.register_loader('markdown', MarkdownLoader)
