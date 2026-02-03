"""
JSON分块策略
"""

import time
import json
from typing import List, Generator, Dict, Any, Union
from .base_splitter import BaseSplitter

class JSONSplitter(BaseSplitter):
    """
    JSON分块策略，专门用于处理JSON数据
    """
    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200, 
                 preserve_structure: bool = True, flatten_arrays: bool = False):
        """
        初始化JSON分块器
        
        Args:
            chunk_size: 每个chunk的最大大小
            chunk_overlap: chunk之间的重叠大小
            preserve_structure: 是否保留JSON结构
            flatten_arrays: 是否展平数组
        """
        super().__init__(chunk_size, chunk_overlap)
        self.preserve_structure = preserve_structure
        self.flatten_arrays = flatten_arrays
    
    def split(self, text: str) -> List[str]:
        """
        分割JSON文本
        
        Args:
            text: 要分割的JSON文本
            
        Returns:
            分割后的文本块列表
        """
        if not text:
            return []
        
        start_time = time.time()
        
        try:
            # 解析JSON
            data = json.loads(text)
            
            # 根据JSON类型进行分块
            if isinstance(data, dict):
                chunks = self._split_dict(data)
            elif isinstance(data, list):
                chunks = self._split_array(data)
            else:
                # 基本类型，直接返回
                chunks = [text]
            
        except json.JSONDecodeError:
            # JSON解析失败，使用默认的分块策略
            from ..chunkers import SentenceSplitter
            splitter = SentenceSplitter(self.chunk_size, self.chunk_overlap)
            return splitter.split(text)
        
        end_time = time.time()
        self.last_split_time = end_time - start_time
        
        return chunks
    
    def split_streaming(self, text: str) -> Generator[str, None, None]:
        """
        流式分割JSON文本
        
        Args:
            text: 要分割的JSON文本
            
        Yields:
            分割后的文本块
        """
        for chunk in self.split(text):
            yield chunk
    
    def _split_dict(self, data: Dict[str, Any]) -> List[str]:
        """
        分割字典
        
        Args:
            data: 字典数据
            
        Returns:
            分割后的文本块列表
        """
        chunks = []
        current_chunk = {}
        current_size = 0
        
        for key, value in data.items():
            # 将键值对转换为字符串
            key_value_str = json.dumps({key: value}, ensure_ascii=False)
            key_value_size = len(key_value_str)
            
            if current_size + key_value_size > self.chunk_size and current_chunk:
                # 保存当前块
                if self.preserve_structure:
                    chunks.append(json.dumps(current_chunk, ensure_ascii=False))
                else:
                    chunks.append('\n'.join([f"{k}: {json.dumps(v, ensure_ascii=False)}" 
                                           for k, v in current_chunk.items()]))
                
                # 开始新块
                current_chunk = {}
                current_size = 0
            
            current_chunk[key] = value
            current_size += key_value_size
        
        # 添加最后一个块
        if current_chunk:
            if self.preserve_structure:
                chunks.append(json.dumps(current_chunk, ensure_ascii=False))
            else:
                chunks.append('\n'.join([f"{k}: {json.dumps(v, ensure_ascii=False)}" 
                                       for k, v in current_chunk.items()]))
        
        return chunks
    
    def _split_array(self, data: List[Any]) -> List[str]:
        """
        分割数组
        
        Args:
            data: 数组数据
            
        Returns:
            分割后的文本块列表
        """
        chunks = []
        current_chunk = []
        current_size = 0
        
        for item in data:
            # 将数组元素转换为字符串
            item_str = json.dumps(item, ensure_ascii=False)
            item_size = len(item_str)
            
            if current_size + item_size > self.chunk_size and current_chunk:
                # 保存当前块
                if self.preserve_structure:
                    chunks.append(json.dumps(current_chunk, ensure_ascii=False))
                else:
                    chunks.append('\n'.join([json.dumps(item, ensure_ascii=False) 
                                           for item in current_chunk]))
                
                # 开始新块
                current_chunk = []
                current_size = 0
            
            current_chunk.append(item)
            current_size += item_size
        
        # 添加最后一个块
        if current_chunk:
            if self.preserve_structure:
                chunks.append(json.dumps(current_chunk, ensure_ascii=False))
            else:
                chunks.append('\n'.join([json.dumps(item, ensure_ascii=False) 
                                       for item in current_chunk]))
        
        return chunks
    
    def _flatten_json(self, data: Union[Dict, List], parent_key: str = '', sep: str = '.') -> Dict[str, Any]:
        """
        展平JSON结构
        
        Args:
            data: JSON数据
            parent_key: 父键
            sep: 分隔符
            
        Returns:
            展平后的字典
        """
        items = []
        
        if isinstance(data, dict):
            for key, value in data.items():
                new_key = f"{parent_key}{sep}{key}" if parent_key else key
                if isinstance(value, (dict, list)):
                    items.extend(self._flatten_json(value, new_key, sep=sep).items())
                else:
                    items.append((new_key, value))
        elif isinstance(data, list):
            for i, value in enumerate(data):
                new_key = f"{parent_key}{sep}{i}" if parent_key else str(i)
                if isinstance(value, (dict, list)):
                    items.extend(self._flatten_json(value, new_key, sep=sep).items())
                else:
                    items.append((new_key, value))
        else:
            items.append((parent_key, data))
        
        return dict(items)
