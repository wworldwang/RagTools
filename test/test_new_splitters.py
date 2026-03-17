"""
测试新的分块策略
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunks.splitters import (
    MarkdownSplitter,
    HTMLSplitter,
    CodeSplitter,
    SmartSplitter,
    KeywordSplitter
)
from chunks.chunkers import split_text

test_markdown = """# 标题1
这是一个示例段落。

## 标题2
这是另一个段落。

### 列表
- 列表项1
- 列表项2
- 列表项3

### 代码块
```python
def hello():
    print("Hello, world!")
```

### 引用
> 这是一个引用示例
> 引用的第二行

### 表格
| 列1 | 列2 | 列3 |
|-----|-----|-----|
| 行1 | 数据1 | 数据2 |
| 行2 | 数据3 | 数据4 |
"""

test_html = """<!DOCTYPE html>
<html>
<head>
    <title>测试页面</title>
</head>
<body>
    <h1>主标题</h1>
    <p>这是一个段落。</p>
    <h2>子标题</h2>
    <p>这是另一个段落。</p>
    <ul>
        <li>列表项1</li>
        <li>列表项2</li>
        <li>列表项3</li>
    </ul>
    <blockquote>
        <p>这是一个引用。</p>
    </blockquote>
</body>
</html>
"""

test_code = """import os
import sys

def main():
    print("Hello, world!")
    
    x = 10
    y = 20
    
    result = add(x, y)
    print(f"Result: {result}")

def add(a, b):
    return a + b

class Calculator:
    def __init__(self):
        self.value = 0
    
    def add(self, x):
        self.value += x
    
    def get_value(self):
        return self.value

if __name__ == "__main__":
    main()
"""

test_plain = """这是一个测试文本，用于测试智能分块策略。

第一部分：介绍
这是一个示例文本，包含多个段落、句子和不同类型的内容。

第二部分：列表
- 列表项1：这是第一个列表项
- 列表项2：这是第二个列表项
- 列表项3：这是第三个列表项

第三部分：更多内容
这是最后一部分内容，用于测试分块策略的边界情况。
"""

def test_markdown_splitter():
    print("\n=== 测试 MarkdownSplitter ===")
    splitter = MarkdownSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split(test_markdown)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}): {chunk[:100]}...")

def test_html_splitter():
    print("\n=== 测试 HTMLSplitter ===")
    splitter = HTMLSplitter(chunk_size=300, chunk_overlap=50)
    chunks = splitter.split(test_html)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}): {chunk[:100]}...")

def test_code_splitter():
    print("\n=== 测试 CodeSplitter ===")
    splitter = CodeSplitter(chunk_size=300, chunk_overlap=50, language='python')
    chunks = splitter.split(test_code)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}): {chunk[:100]}...")

def test_smart_splitter():
    print("\n=== 测试 SmartSplitter ===")
    splitter = SmartSplitter(chunk_size=300, chunk_overlap=50, auto_detect=True)
    
    print("测试Markdown文本:")
    chunks = splitter.split(test_markdown)
    print(f"分割成 {len(chunks)} 个块")
    
    print("测试HTML文本:")
    chunks = splitter.split(test_html)
    print(f"分割成 {len(chunks)} 个块")
    
    print("测试代码文本:")
    chunks = splitter.split(test_code)
    print(f"分割成 {len(chunks)} 个块")
    
    print("测试普通文本:")
    chunks = splitter.split(test_plain)
    print(f"分割成 {len(chunks)} 个块")

def test_keyword_splitter():
    print("\n=== 测试 KeywordSplitter ===")
    splitter = KeywordSplitter(chunk_size=300, chunk_overlap=50, keywords={'函数', '类', '列表', '标题'})
    chunks = splitter.split(test_plain)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}): {chunk[:100]}...")

def test_split_text_function():
    print("\n=== 测试 split_text 函数 ===")
    
    chunks = split_text(test_markdown, 'markdown', chunk_size=300, chunk_overlap=50)
    print(f"Markdown分块器: {len(chunks)} 个块")
    
    chunks = split_text(test_html, 'html', chunk_size=300, chunk_overlap=50)
    print(f"HTML分块器: {len(chunks)} 个块")
    
    chunks = split_text(test_code, 'code', chunk_size=300, chunk_overlap=50, language='python')
    print(f"Code分块器: {len(chunks)} 个块")
    
    chunks = split_text(test_plain, 'smart', chunk_size=300, chunk_overlap=50)
    print(f"Smart分块器: {len(chunks)} 个块")
    
    chunks = split_text(test_plain, 'keyword', chunk_size=300, chunk_overlap=50, keywords={'函数', '类', '列表', '标题'})
    print(f"Keyword分块器: {len(chunks)} 个块")

if __name__ == "__main__":
    print("开始测试新的分块策略...")
    
    test_markdown_splitter()
    test_html_splitter()
    test_code_splitter()
    test_smart_splitter()
    test_keyword_splitter()
    test_split_text_function()
    
    print("\n测试完成！")
