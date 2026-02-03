import os
from abc import ABC, abstractmethod
from typing import List, Dict, Any
import requests
from bs4 import BeautifulSoup
from PyPDF2 import PdfReader
from docx import Document
import csv

class BaseLoader(ABC):
    @abstractmethod
    def load(self, path: str) -> str:
        pass

class TextLoader(BaseLoader):
    def load(self, path: str) -> str:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()

class PDFFileLoader(BaseLoader):
    def load(self, path: str) -> str:
        text = ''
        with open(path, 'rb') as f:
            reader = PdfReader(f)
            for page in reader.pages:
                text += page.extract_text() or ''
        return text

class WordLoader(BaseLoader):
    def load(self, path: str) -> str:
        doc = Document(path)
        text = ''
        for para in doc.paragraphs:
            text += para.text + '\n'
        return text

class MarkdownLoader(BaseLoader):
    def load(self, path: str) -> str:
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            return f.read()

class CSVLoader(BaseLoader):
    def load(self, path: str) -> str:
        text = ''
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            reader = csv.reader(f)
            for row in reader:
                text += ','.join(row) + '\n'
        return text

class WebLoader(BaseLoader):
    def load(self, path: str) -> str:
        response = requests.get(path)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # 移除脚本和样式
        for script in soup(['script', 'style']):
            script.decompose()
        
        text = soup.get_text(separator='\n', strip=True)
        # 清理空白行
        text = '\n'.join(line for line in text.split('\n') if line.strip())
        return text

class LoaderFactory:
    @staticmethod
    def get_loader(file_path: str) -> BaseLoader:
        ext = os.path.splitext(file_path)[1].lower()
        if ext in ['.txt', '.text']:
            return TextLoader()
        elif ext == '.pdf':
            return PDFFileLoader()
        elif ext in ['.docx', '.doc']:
            return WordLoader()
        elif ext in ['.md', '.markdown']:
            return MarkdownLoader()
        elif ext == '.csv':
            return CSVLoader()
        elif file_path.startswith(('http://', 'https://')):
            return WebLoader()
        else:
            raise ValueError(f"Unsupported file type: {ext}")

def load_file(path: str) -> str:
    loader = LoaderFactory.get_loader(path)
    return loader.load(path)
