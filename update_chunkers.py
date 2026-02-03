"""
更新chunkers.py文件，添加新的分块策略
"""

# 读取文件
with open('chunks/chunkers.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 更新导入部分
old_import = '''from .splitters import (
    TokenSplitter,
    HierarchicalSplitter,
    ContentAwareSplitter,
    RegexSplitter,
    CustomBoundarySplitter,
    FixedSizeSplitter
)'''

new_import = '''from .splitters import (
    TokenSplitter,
    HierarchicalSplitter,
    ContentAwareSplitter,
    RegexSplitter,
    CustomBoundarySplitter,
    FixedSizeSplitter,
    MarkdownSplitter,
    HTMLSplitter,
    CodeSplitter,
    SmartSplitter,
    KeywordSplitter
)'''

content = content.replace(old_import, new_import)

# 更新SplitterFactory
old_factory = '''        elif splitter_type == 'fixed_size':
            return FixedSizeSplitter(**kwargs)
        else:
            raise ValueError(f"Unsupported splitter type: {splitter_type}")'''

new_factory = '''        elif splitter_type == 'fixed_size':
            return FixedSizeSplitter(**kwargs)
        elif splitter_type == 'markdown':
            return MarkdownSplitter(**kwargs)
        elif splitter_type == 'html':
            return HTMLSplitter(**kwargs)
        elif splitter_type == 'code':
            return CodeSplitter(**kwargs)
        elif splitter_type == 'smart':
            return SmartSplitter(**kwargs)
        elif splitter_type == 'keyword':
            return KeywordSplitter(**kwargs)
        else:
            raise ValueError(f"Unsupported splitter type: {splitter_type}")'''

content = content.replace(old_factory, new_factory)

# 写回文件
with open('chunks/chunkers.py', 'w', encoding='utf-8') as f:
    f.write(content)

print('文件更新成功')
