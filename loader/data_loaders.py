from .base import BaseLoader
import csv
import json
import re
from typing import Dict, List, Any, Optional

class CSVLoader(BaseLoader):
    """
    CSV文件加载器
    """
    def __init__(self, delimiter: str = ','):
        """
        初始化CSV加载器
        
        Args:
            delimiter: 分隔符
        """
        self.delimiter = delimiter
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载CSV文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                delimiter: 分隔符
                encoding: 文件编码
                clean_text: 是否清理文本
                max_rows: 最大读取行数
                include_header: 是否包含表头
            
        Returns:
            加载的文本内容
        """
        delimiter = kwargs.get('delimiter', self.delimiter)
        encoding = kwargs.get('encoding', 'utf-8')
        clean_text = kwargs.get('clean_text', True)
        max_rows = kwargs.get('max_rows', None)
        include_header = kwargs.get('include_header', True)
        
        try:
            text = ''
            row_count = 0
            
            with open(path, 'r', encoding=encoding, newline='') as f:
                reader = csv.reader(f, delimiter=delimiter)
                
                # 读取表头
                if include_header:
                    try:
                        header = next(reader)
                        if clean_text:
                            header = [self._clean_text(h) for h in header]
                        text += f"Header: {', '.join(header)}\n\n"
                    except StopIteration:
                        pass
                
                # 读取数据行
                for row in reader:
                    if max_rows is not None and row_count >= max_rows:
                        break
                    
                    if clean_text:
                        row = [self._clean_text(cell) for cell in row]
                    
                    text += f"Row {row_count + 1}: {', '.join(row)}\n"
                    row_count += 1
                
                if max_rows is not None and row_count >= max_rows:
                    text += f"\n... (truncated to {max_rows} rows)"
            
            return text
        except Exception as e:
            raise Exception(f"Error loading CSV file {path}: {str(e)}")
    
    def _clean_text(self, text: str) -> str:
        """
        清理文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 移除首尾空白
        text = text.strip()
        return text

class JSONLoader(BaseLoader):
    """
    JSON文件加载器
    """
    def __init__(self):
        """
        初始化JSON加载器
        """
        pass
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载JSON文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                encoding: 文件编码
                clean_text: 是否清理文本
                indent: 缩进空格数
                max_depth: 最大递归深度
            
        Returns:
            加载的文本内容
        """
        encoding = kwargs.get('encoding', 'utf-8')
        clean_text = kwargs.get('clean_text', True)
        indent = kwargs.get('indent', 2)
        max_depth = kwargs.get('max_depth', None)
        
        try:
            with open(path, 'r', encoding=encoding) as f:
                data = json.load(f)
            
            # 转换为格式化文本
            text = self._format_json(data, indent=indent, max_depth=max_depth)
            
            if clean_text:
                text = self._clean_text(text)
            
            return text
        except Exception as e:
            raise Exception(f"Error loading JSON file {path}: {str(e)}")
    
    def _format_json(self, data: Any, indent: int = 2, max_depth: Optional[int] = None, current_depth: int = 0) -> str:
        """
        格式化JSON数据
        
        Args:
            data: JSON数据
            indent: 缩进空格数
            max_depth: 最大递归深度
            current_depth: 当前深度
            
        Returns:
            格式化后的文本
        """
        if max_depth is not None and current_depth >= max_depth:
            return "... (truncated due to depth limit)"
        
        prefix = ' ' * (current_depth * indent)
        
        if isinstance(data, dict):
            text = ''
            for key, value in data.items():
                text += f"{prefix}{key}: {self._format_json(value, indent, max_depth, current_depth + 1)}\n"
            return text
        elif isinstance(data, list):
            text = ''
            for i, item in enumerate(data):
                text += f"{prefix}[{i}]: {self._format_json(item, indent, max_depth, current_depth + 1)}\n"
            return text
        else:
            return str(data)
    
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

class ExcelLoader(BaseLoader):
    """
    Excel文件加载器
    """
    def __init__(self):
        """
        初始化Excel加载器
        """
        try:
            import pandas as pd
            self.pd = pd
        except ImportError:
            raise ImportError("Please install pandas and openpyxl: pip install pandas openpyxl")
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载Excel文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                sheet_name: 工作表名称，None表示所有工作表
                encoding: 文件编码
                clean_text: 是否清理文本
                max_rows: 最大读取行数
                include_header: 是否包含表头
            
        Returns:
            加载的文本内容
        """
        sheet_name = kwargs.get('sheet_name', None)
        encoding = kwargs.get('encoding', 'utf-8')
        clean_text = kwargs.get('clean_text', True)
        max_rows = kwargs.get('max_rows', None)
        include_header = kwargs.get('include_header', True)
        
        try:
            text = ''
            
            # 读取Excel文件
            if sheet_name is None:
                # 读取所有工作表
                excel_data = self.pd.read_excel(path, sheet_name=None)
                for sheet in excel_data:
                    text += f"[Sheet: {sheet}]\n"
                    df = excel_data[sheet]
                    text += self._format_dataframe(df, max_rows, include_header, clean_text)
                    text += '\n\n'
            else:
                # 读取指定工作表
                df = self.pd.read_excel(path, sheet_name=sheet_name)
                text += f"[Sheet: {sheet_name}]\n"
                text += self._format_dataframe(df, max_rows, include_header, clean_text)
            
            return text
        except Exception as e:
            raise Exception(f"Error loading Excel file {path}: {str(e)}")
    
    def _format_dataframe(self, df, max_rows, include_header, clean_text) -> str:
        """
        格式化DataFrame
        
        Args:
            df: DataFrame对象
            max_rows: 最大读取行数
            include_header: 是否包含表头
            clean_text: 是否清理文本
            
        Returns:
            格式化后的文本
        """
        text = ''
        
        # 处理表头
        if include_header:
            headers = list(df.columns)
            if clean_text:
                headers = [self._clean_text(str(h)) for h in headers]
            text += f"Header: {', '.join(headers)}\n\n"
        
        # 处理数据行
        if max_rows is not None:
            df = df.head(max_rows)
        
        for i, row in df.iterrows():
            row_data = [str(cell) if self.pd.notna(cell) else '' for cell in row]
            if clean_text:
                row_data = [self._clean_text(cell) for cell in row_data]
            text += f"Row {i + 1}: {', '.join(row_data)}\n"
        
        if max_rows is not None and len(df) >= max_rows:
            text += f"\n... (truncated to {max_rows} rows)"
        
        return text
    
    def _clean_text(self, text: str) -> str:
        """
        清理文本
        
        Args:
            text: 原始文本
            
        Returns:
            清理后的文本
        """
        # 移除首尾空白
        text = text.strip()
        return text

class XMLLoader(BaseLoader):
    """
    XML文件加载器
    """
    def __init__(self):
        """
        初始化XML加载器
        """
        try:
            import xml.etree.ElementTree as ET
            self.ET = ET
        except ImportError:
            raise ImportError("xml.etree.ElementTree is part of the standard library")
    
    def load(self, path: str, **kwargs) -> str:
        """
        加载XML文件
        
        Args:
            path: 文件路径
            **kwargs: 额外参数
                encoding: 文件编码
                clean_text: 是否清理文本
                max_depth: 最大递归深度
            
        Returns:
            加载的文本内容
        """
        encoding = kwargs.get('encoding', 'utf-8')
        clean_text = kwargs.get('clean_text', True)
        max_depth = kwargs.get('max_depth', None)
        
        try:
            tree = self.ET.parse(path)
            root = tree.getroot()
            
            # 转换为格式化文本
            text = self._format_xml(root, max_depth=max_depth)
            
            if clean_text:
                text = self._clean_text(text)
            
            return text
        except Exception as e:
            raise Exception(f"Error loading XML file {path}: {str(e)}")
    
    def _format_xml(self, element, indent: int = 0, max_depth: Optional[int] = None) -> str:
        """
        格式化XML元素
        
        Args:
            element: XML元素
            indent: 缩进空格数
            max_depth: 最大递归深度
            
        Returns:
            格式化后的文本
        """
        if max_depth is not None and indent >= max_depth:
            return "... (truncated due to depth limit)"
        
        prefix = ' ' * indent
        text = f"{prefix}{element.tag}"
        
        # 添加属性
        if element.attrib:
            attrs = ' '.join([f"{k}='{v}'" for k, v in element.attrib.items()])
            text += f" [{attrs}]"
        
        # 添加文本内容
        if element.text and element.text.strip():
            text += f": {element.text.strip()}"
        text += '\n'
        
        # 处理子元素
        for child in element:
            text += self._format_xml(child, indent + 2, max_depth)
        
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

# 注册加载器
from .base import LoaderFactory
LoaderFactory.register_loader('csv', CSVLoader)
LoaderFactory.register_loader('json', JSONLoader)
LoaderFactory.register_loader('xls', ExcelLoader)
LoaderFactory.register_loader('xlsx', ExcelLoader)
LoaderFactory.register_loader('xml', XMLLoader)
