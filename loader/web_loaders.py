from .base import BaseLoader
import requests
from bs4 import BeautifulSoup
from typing import Optional, Dict, Any
import re

class WebLoader(BaseLoader):
    """
    网页加载器
    """
    def __init__(self, timeout: int = 30):
        """
        初始化网页加载器
        
        Args:
            timeout: 请求超时时间（秒）
        """
        self.timeout = timeout
    
    def load(self, url: str, **kwargs) -> str:
        """
        加载网页内容
        
        Args:
            url: 网页URL
            **kwargs: 额外参数
                timeout: 请求超时时间
                headers: 请求头
                clean_text: 是否清理文本
                remove_scripts: 是否移除脚本
                remove_styles: 是否移除样式
                extract_metadata: 是否提取元数据
            
        Returns:
            加载的文本内容
        """
        timeout = kwargs.get('timeout', self.timeout)
        headers = kwargs.get('headers', {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })
        clean_text = kwargs.get('clean_text', True)
        remove_scripts = kwargs.get('remove_scripts', True)
        remove_styles = kwargs.get('remove_styles', True)
        extract_metadata = kwargs.get('extract_metadata', True)
        
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # 提取元数据
            metadata = ''
            if extract_metadata:
                metadata = self._extract_metadata(soup)
            
            # 移除脚本和样式
            if remove_scripts:
                for script in soup(['script', 'noscript']):
                    script.decompose()
            if remove_styles:
                for style in soup(['style', 'link']):
                    style.decompose()
            
            # 提取文本
            text = soup.get_text(separator='\n', strip=True)
            
            # 清理文本
            if clean_text:
                text = self._clean_text(text)
            
            # 组合结果
            result = ''
            if metadata:
                result += f"[Metadata]\n{metadata}\n\n"
            result += f"[Content]\n{text}"
            
            return result
        except Exception as e:
            raise Exception(f"Error loading web page {url}: {str(e)}")
    
    def _extract_metadata(self, soup: BeautifulSoup) -> str:
        """
        提取网页元数据
        
        Args:
            soup: BeautifulSoup对象
            
        Returns:
            提取的元数据
        """
        metadata = []
        
        # 提取标题
        title = soup.find('title')
        if title and title.text:
            metadata.append(f"Title: {title.text.strip()}")
        
        # 提取描述
        description = soup.find('meta', attrs={'name': 'description'})
        if description and description.get('content'):
            metadata.append(f"Description: {description['content'].strip()}")
        
        # 提取关键词
        keywords = soup.find('meta', attrs={'name': 'keywords'})
        if keywords and keywords.get('content'):
            metadata.append(f"Keywords: {keywords['content'].strip()}")
        
        return '\n'.join(metadata)
    
    def _clean_text(self, text: str) -> str:
        """
        清理文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 清理空白行
        text = '\n'.join(line for line in text.split('\n') if line.strip())
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除首尾空白
        text = text.strip()
        return text

class HTMLLoader(BaseLoader):
    """
    HTML文件加载器
    """
    def __init__(self):
        """
        初始化HTML加载器
        """
        pass
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载HTML文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                encoding: 文件编码
                clean_text: 是否清理文本
                remove_scripts: 是否移除脚本
                remove_styles: 是否移除样式
                extract_metadata: 是否提取元数据
            
        Returns:
            加载的文本内容
        """
        encoding = kwargs.get('encoding', 'utf-8')
        clean_text = kwargs.get('clean_text', True)
        remove_scripts = kwargs.get('remove_scripts', True)
        remove_styles = kwargs.get('remove_styles', True)
        extract_metadata = kwargs.get('extract_metadata', True)
        
        try:
            with open(path, 'r', encoding=encoding, errors='ignore') as f:
                content = f.read()
            
            soup = BeautifulSoup(content, 'html.parser')
            
            # 提取元数据
            metadata = ''
            if extract_metadata:
                metadata = self._extract_metadata(soup)
            
            # 移除脚本和样式
            if remove_scripts:
                for script in soup(['script', 'noscript']):
                    script.decompose()
            if remove_styles:
                for style in soup(['style', 'link']):
                    style.decompose()
            
            # 提取文本
            text = soup.get_text(separator='\n', strip=True)
            
            # 清理文本
            if clean_text:
                text = self._clean_text(text)
            
            # 组合结果
            result = ''
            if metadata:
                result += f"[Metadata]\n{metadata}\n\n"
            result += f"[Content]\n{text}"
            
            return result
        except Exception as e:
            raise Exception(f"Error loading HTML file {path}: {str(e)}")
    
    def _extract_metadata(self, soup: BeautifulSoup) -> str:
        """
        提取HTML元数据
        
        Args:
            soup: BeautifulSoup对象
            
        Returns:
            提取的元数据
        """
        metadata = []
        
        # 提取标题
        title = soup.find('title')
        if title and title.text:
            metadata.append(f"Title: {title.text.strip()}")
        
        # 提取描述
        description = soup.find('meta', attrs={'name': 'description'})
        if description and description.get('content'):
            metadata.append(f"Description: {description['content'].strip()}")
        
        # 提取关键词
        keywords = soup.find('meta', attrs={'name': 'keywords'})
        if keywords and keywords.get('content'):
            metadata.append(f"Keywords: {keywords['content'].strip()}")
        
        return '\n'.join(metadata)
    
    def _clean_text(self, text: str) -> str:
        """
        清理文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 清理空白行
        text = '\n'.join(line for line in text.split('\n') if line.strip())
        # 移除多余空白
        text = re.sub(r'\s+', ' ', text)
        # 移除首尾空白
        text = text.strip()
        return text

# 注册加载器
from .base import LoaderFactory
LoaderFactory.register_loader('html', HTMLLoader)
LoaderFactory.register_loader('htm', HTMLLoader)
