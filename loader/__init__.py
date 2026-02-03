"""
数据加载模块

该模块提供多种数据加载器，用于从不同来源加载数据，包括：

1. 文本文件：txt、text、md、markdown
2. 文档文件：pdf、docx、doc、ppt、pptx
3. 数据文件：csv、json、xls、xlsx、xml
4. 网络资源：http、https
5. HTML文件：html、htm

主要功能：
- 自动识别文件类型并选择合适的加载器
- 支持批量加载多个文件
- 提供丰富的参数控制加载行为
- 支持提取文件中的表格、图片描述等内容
- 支持清理和格式化加载的文本

使用示例：
    from loader import load_file, load_batch
    
    # 加载单个文件
    text = load_file('example.pdf')
    
    # 加载网页
    web_text = load_file('https://example.com')
    
    # 批量加载文件
    results = load_batch(['file1.txt', 'file2.pdf'])
    
    # 带参数加载
    pdf_text = load_file('document.pdf', max_pages=10, start_page=2)
"""

from .base import (
    BaseLoader,
    LoaderFactory,
    load_file,
    load_batch
)

__all__ = [
    "BaseLoader",
    "LoaderFactory",
    "load_file",
    "load_batch"
]
