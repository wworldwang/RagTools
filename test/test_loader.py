import os
import sys
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loader import load_file, load_batch

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('loader-test')

def test_text_loader():
    """
    测试文本加载器
    """
    logger.info("测试文本加载器...")
    
    # 创建测试文件
    test_content = "这是一个测试文本文件。\n包含多行内容。"
    with open('test.txt', 'w', encoding='utf-8') as f:
        f.write(test_content)
    
    try:
        # 测试基本加载
        text = load_file('test.txt')
        logger.info(f"文本加载成功: {text[:50]}...")
        
        # 测试批量加载
        results = load_batch(['test.txt'])
        logger.info(f"批量加载成功: {len(results)} 个文件")
        
    finally:
        # 清理测试文件
        if os.path.exists('test.txt'):
            os.remove('test.txt')

def test_markdown_loader():
    """
    测试Markdown加载器
    """
    logger.info("测试Markdown加载器...")
    
    # 创建测试文件
    test_content = "# 测试标题\n\n这是一个**测试**Markdown文件。"
    with open('test.md', 'w', encoding='utf-8') as f:
        f.write(test_content)
    
    try:
        # 测试基本加载
        text = load_file('test.md')
        logger.info(f"Markdown加载成功: {text[:50]}...")
        
        # 测试移除Markdown标记
        text_no_markdown = load_file('test.md', remove_markdown=True)
        logger.info(f"移除Markdown标记成功: {text_no_markdown[:50]}...")
        
    finally:
        # 清理测试文件
        if os.path.exists('test.md'):
            os.remove('test.md')

def test_csv_loader():
    """
    测试CSV加载器
    """
    logger.info("测试CSV加载器...")
    
    # 创建测试文件
    test_content = "name,age,city\nAlice,30,New York\nBob,25,London"
    with open('test.csv', 'w', encoding='utf-8', newline='') as f:
        f.write(test_content)
    
    try:
        # 测试基本加载
        text = load_file('test.csv')
        logger.info(f"CSV加载成功: {text[:50]}...")
        
        # 测试带参数加载
        text_truncated = load_file('test.csv', max_rows=1)
        logger.info(f"CSV截断加载成功: {text_truncated[:50]}...")
        
    finally:
        # 清理测试文件
        if os.path.exists('test.csv'):
            os.remove('test.csv')

def test_json_loader():
    """
    测试JSON加载器
    """
    logger.info("测试JSON加载器...")
    
    # 创建测试文件
    test_content = '{"name": "Alice", "age": 30, "city": "New York"}'
    with open('test.json', 'w', encoding='utf-8') as f:
        f.write(test_content)
    
    try:
        # 测试基本加载
        text = load_file('test.json')
        logger.info(f"JSON加载成功: {text[:50]}...")
        
    finally:
        # 清理测试文件
        if os.path.exists('test.json'):
            os.remove('test.json')

def test_web_loader():
    """
    测试网页加载器
    """
    logger.info("测试网页加载器...")
    
    try:
        # 测试加载简单网页
        text = load_file('https://example.com', max_depth=2)
        logger.info(f"网页加载成功: {text[:100]}...")
        
    except Exception as e:
        logger.warning(f"网页加载测试失败（可能是网络问题）: {str(e)}")

def test_loaders():
    """
    测试所有加载器
    """
    logger.info("开始测试所有加载器...")
    
    test_text_loader()
    test_markdown_loader()
    test_csv_loader()
    test_json_loader()
    test_web_loader()
    
    logger.info("所有加载器测试完成！")

if __name__ == "__main__":
    test_loaders()
