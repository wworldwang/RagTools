import logging
import time
import json
import os
import hashlib
import re
import string
from typing import List, Dict, Any, Optional

# 日志配置
def setup_logger(name: str = 'rag-tools', level: int = logging.INFO) -> logging.Logger:
    """
    配置日志记录器
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(level)
        handler = logging.StreamHandler()
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger

# 文本处理工具
def clean_text(text: str) -> str:
    """
    清理文本
    """
    # 移除多余空白
    text = re.sub(r'\s+', ' ', text)
    # 移除首尾空白
    text = text.strip()
    return text

def tokenize_text(text: str) -> List[str]:
    """
    简单分词
    """
    # 移除标点
    text = text.translate(str.maketrans('', '', string.punctuation))
    # 分词
    tokens = text.lower().split()
    return tokens

# 文件操作工具
def read_file(file_path: str, encoding: str = 'utf-8') -> str:
    """
    读取文件
    """
    with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
        return f.read()

def write_file(file_path: str, content: str, encoding: str = 'utf-8') -> None:
    """
    写入文件
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding=encoding) as f:
        f.write(content)

def read_json(file_path: str, encoding: str = 'utf-8') -> Dict[str, Any]:
    """
    读取JSON文件
    """
    with open(file_path, 'r', encoding=encoding) as f:
        return json.load(f)

def write_json(file_path: str, data: Dict[str, Any], encoding: str = 'utf-8') -> None:
    """
    写入JSON文件
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, 'w', encoding=encoding) as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

# 时间工具
def timer(func):
    """
    计时器装饰器
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        print(f"{func.__name__} 执行时间: {time.time()-start_time:.4f} 秒")
        return result
    return wrapper

class Timer:
    """
    计时器上下文管理器
    """
    def __enter__(self):
        self.start_time = time.time()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        self.duration = self.end_time - self.start_time
        print(f"执行时间: {self.duration:.4f} 秒")

# 哈希工具
def generate_hash(text: str) -> str:
    """
    生成文本哈希值
    """
    return hashlib.md5(text.encode()).hexdigest()

# 数据处理工具
def batch_process(items: List[Any], batch_size: int = 32) -> List[List[Any]]:
    """
    批处理数据
    """
    batches = []
    for i in range(0, len(items), batch_size):
        batches.append(items[i:i+batch_size])
    return batches

def flatten_list(nested_list: List[List[Any]]) -> List[Any]:
    """
    展平嵌套列表
    """
    return [item for sublist in nested_list for item in sublist]

# 配置工具
def load_config(config_path: str) -> Dict[str, Any]:
    """
    加载配置文件
    """
    return read_json(config_path)

# 进度条工具
def progress_bar(iterable, prefix: str = '', suffix: str = '', decimals: int = 1, length: int = 100, fill: str = '█') -> Any:
    """
    进度条
    """
    total = len(iterable)
    def print_progress_bar(iteration):
        percent = (iteration / float(total)) * 100
        filled_length = int(length * iteration // total)
        bar = fill * filled_length + '-' * (length - filled_length)
        print(f'\r{prefix} |{bar}| {percent:.{decimals}f}% {suffix}', end='')
        if iteration == total:
            print()
    
    print_progress_bar(0)
    for i, item in enumerate(iterable):
        yield item
        print_progress_bar(i + 1)

# 错误处理工具
def retry(max_attempts: int = 3, delay: float = 1.0):
    """
    重试装饰器
    """
    def decorator(func):
        def wrapper(*args, **kwargs):
            attempts = 0
            while attempts < max_attempts:
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    attempts += 1
                    if attempts == max_attempts:
                        raise
                    time.sleep(delay)
                    print(f"尝试 {attempts} 失败: {e}, 重试中...")
        return wrapper
    return decorator

# 环境变量工具
def get_env_var(key: str, default: Optional[str] = None) -> Optional[str]:
    """
    获取环境变量
    """
    return os.environ.get(key, default)

# 字符串工具
def truncate_text(text: str, max_length: int = 100, suffix: str = '...') -> str:
    """
    截断文本
    """
    if len(text) <= max_length:
        return text
    return text[:max_length-len(suffix)] + suffix

def replace_multiple(text: str, replacements: Dict[str, str]) -> str:
    """
    批量替换文本
    """
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text

# 字典工具
def safe_get(d: Dict[str, Any], keys: List[str], default: Optional[Any] = None) -> Optional[Any]:
    """
    安全获取嵌套字典值
    """
    for key in keys:
        if isinstance(d, dict) and key in d:
            d = d[key]
        else:
            return default
    return d

def merge_dicts(*dicts: Dict[str, Any]) -> Dict[str, Any]:
    """
    合并字典
    """
    result = {}
    for d in dicts:
        result.update(d)
    return result

# 列表工具
def unique_list(items: List[Any]) -> List[Any]:
    """
    去重列表
    """
    seen = set()
    unique_items = []
    for item in items:
        if item not in seen:
            seen.add(item)
            unique_items.append(item)
    return unique_items

def sort_by_key(items: List[Dict[str, Any]], key: str, reverse: bool = False) -> List[Dict[str, Any]]:
    """
    根据字典键排序列表
    """
    return sorted(items, key=lambda x: x.get(key, 0), reverse=reverse)

# 数值工具
def normalize_score(score: float, min_score: float, max_score: float) -> float:
    """
    归一化分数
    """
    if max_score == min_score:
        return 0.0
    return (score - min_score) / (max_score - min_score)

def clip_value(value: float, min_value: float, max_value: float) -> float:
    """
    裁剪值到指定范围
    """
    return max(min_value, min(value, max_value))

# 路径工具
def get_project_root() -> str:
    """
    获取项目根目录
    """
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def join_paths(*paths: str) -> str:
    """
    连接路径
    """
    return os.path.join(*paths)

def ensure_directory(path: str) -> None:
    """
    确保目录存在
    """
    os.makedirs(path, exist_ok=True)
