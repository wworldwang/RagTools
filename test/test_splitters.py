"""
测试新的分块策略
"""

import sys
import os

# 添加项目根目录到Python路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from chunks.splitters import (
    TokenSplitter,
    HierarchicalSplitter,
    ContentAwareSplitter,
    RegexSplitter,
    CustomBoundarySplitter,
    FixedSizeSplitter
)
from chunks.chunkers import split_text

# 测试文本
test_text = """
这是一个测试文本，用于测试各种分块策略。

第一部分：介绍
这是一个示例文本，包含多个段落、句子和不同类型的内容。

第二部分：列表
- 列表项1：这是第一个列表项
- 列表项2：这是第二个列表项
- 列表项3：这是第三个列表项

第三部分：引用
> 这是一个引用示例
> 引用的第二行

第四部分：代码
```python
# 这是一个Python代码示例
def test_function():
    print("Hello, world!")
```

第五部分：表格
| 列1 | 列2 | 列3 |
|-----|-----|-----|
| 行1 | 数据1 | 数据2 |
| 行2 | 数据3 | 数据4 |

第六部分：长段落
这是一个很长的段落，用于测试分块策略的效果。这个段落包含多个句子，旨在测试不同分块策略如何处理长文本。分块策略需要在保持语义完整性的同时，将文本分割成合适大小的块。不同的分块策略有不同的优缺点，需要根据具体的使用场景选择合适的策略。

第七部分：更多内容
这是最后一部分内容，用于测试分块策略的边界情况。
"""

def test_token_splitter():
    """
    测试TokenSplitter
    """
    print("\n=== 测试 TokenSplitter ===")
    splitter = TokenSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split(test_text)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}): {chunk[:100]}...")

def test_hierarchical_splitter():
    """
    测试HierarchicalSplitter
    """
    print("\n=== 测试 HierarchicalSplitter ===")
    splitter = HierarchicalSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split(test_text)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}): {chunk[:100]}...")

def test_content_aware_splitter():
    """
    测试ContentAwareSplitter
    """
    print("\n=== 测试 ContentAwareSplitter ===")
    splitter = ContentAwareSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split(test_text)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}): {chunk[:100]}...")

def test_regex_splitter():
    """
    测试RegexSplitter
    """
    print("\n=== 测试 RegexSplitter ===")
    splitter = RegexSplitter(chunk_size=300, chunk_overlap=50, pattern=r'[。！？.!?]')
    chunks = splitter.split(test_text)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}): {chunk[:100]}...")

def test_custom_boundary_splitter():
    """
    测试CustomBoundarySplitter
    """
    print("\n=== 测试 CustomBoundarySplitter ===")
    splitter = CustomBoundarySplitter(chunk_size=300, chunk_overlap=50, boundaries={'。', '！', '？', '.', '!', '?', '\n'})
    chunks = splitter.split(test_text)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}): {chunk[:100]}...")

def test_fixed_size_splitter():
    """
    测试FixedSizeSplitter
    """
    print("\n=== 测试 FixedSizeSplitter ===")
    splitter = FixedSizeSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split(test_text)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}): {chunk[:100]}...")

def test_split_text_function():
    """
    测试split_text函数
    """
    print("\n=== 测试 split_text 函数 ===")
    
    # 测试token分块器
    chunks = split_text(test_text, 'token', chunk_size=300, chunk_overlap=50)
    print(f"Token分块器: {len(chunks)} 个块")
    
    # 测试hierarchical分块器
    chunks = split_text(test_text, 'hierarchical', chunk_size=300, chunk_overlap=50)
    print(f"Hierarchical分块器: {len(chunks)} 个块")
    
    # 测试content_aware分块器
    chunks = split_text(test_text, 'content_aware', chunk_size=300, chunk_overlap=50)
    print(f"ContentAware分块器: {len(chunks)} 个块")
    
    # 测试regex分块器
    chunks = split_text(test_text, 'regex', chunk_size=300, chunk_overlap=50, pattern=r'[。！？.!?]')
    print(f"Regex分块器: {len(chunks)} 个块")
    
    # 测试custom_boundary分块器
    chunks = split_text(test_text, 'custom_boundary', chunk_size=300, chunk_overlap=50)
    print(f"CustomBoundary分块器: {len(chunks)} 个块")
    
    # 测试fixed_size分块器
    chunks = split_text(test_text, 'fixed_size', chunk_size=300, chunk_overlap=50)
    print(f"FixedSize分块器: {len(chunks)} 个块")

if __name__ == "__main__":
    print("开始测试新的分块策略...")
    print(f"测试文本长度: {len(test_text)}")
    
    test_token_splitter()
    test_hierarchical_splitter()
    test_content_aware_splitter()
    test_regex_splitter()
    test_custom_boundary_splitter()
    test_fixed_size_splitter()
    test_split_text_function()
    
    print("\n测试完成！")
