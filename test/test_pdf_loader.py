import os
import sys
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loader import load_file
import tempfile

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('pdf-loader-test')

def create_test_pdf():
    """
    创建测试PDF文件
    """
    # 这里简化处理，实际项目中可能需要使用库来创建PDF
    # 我们只创建一个文本文件作为测试
    test_content = "这是一个测试PDF文件。\n包含多行内容。\n\n[链接示例]\nhttps://example.com"
    with open('test.txt', 'w', encoding='utf-8') as f:
        f.write(test_content)
    return 'test.txt'

def test_basic_pdf_loader():
    """
    测试基本PDF加载器
    """
    logger.info("测试基本PDF加载器...")
    
    # 创建测试文件
    test_file = create_test_pdf()
    
    try:
        # 测试基本加载
        text = load_file(test_file)
        logger.info(f"基本加载成功: {text[:50]}...")
        
        # 测试批量加载
        from loader import load_batch
        results = load_batch([test_file])
        logger.info(f"批量加载成功: {len(results)} 个文件")
        
    finally:
        # 清理测试文件
        if os.path.exists(test_file):
            os.remove(test_file)

def test_advanced_features():
    """
    测试PDF加载器高级功能
    """
    logger.info("测试PDF加载器高级功能...")
    
    # 创建测试文件
    test_file = create_test_pdf()
    
    try:
        # 测试并行处理
        logger.info("测试并行处理...")
        text = load_file(test_file, parallel=True)
        logger.info(f"并行处理成功: {text[:50]}...")
        
        # 测试图片输出目录
        with tempfile.TemporaryDirectory() as temp_dir:
            logger.info(f"测试图片输出到临时目录: {temp_dir}")
            text = load_file(test_file, extract_images=True, image_output_dir=temp_dir)
            logger.info(f"图片输出成功: {text[:50]}...")
            
            # 检查是否创建了图片目录
            if os.path.exists(temp_dir):
                files = os.listdir(temp_dir)
                logger.info(f"临时目录中的文件: {files}")
        
        # 测试其他参数
        logger.info("测试其他参数...")
        text = load_file(test_file, max_pages=1, start_page=0, clean_text=True)
        logger.info(f"参数测试成功: {text[:50]}...")
        
    finally:
        # 清理测试文件
        if os.path.exists(test_file):
            os.remove(test_file)

def test_advanced_pdf_loader():
    """
    测试高级PDF加载器
    """
    logger.info("测试高级PDF加载器...")
    
    # 创建测试文件
    test_file = create_test_pdf()
    
    try:
        # 测试高级加载器
        text = load_file(test_file, loader_type='advanced')
        logger.info(f"高级加载器测试成功: {text[:50]}...")
        
        # 测试高级加载器的表格提取
        text = load_file(test_file, loader_type='advanced', extract_tables=True)
        logger.info(f"高级加载器表格提取测试成功: {text[:50]}...")
        
    finally:
        # 清理测试文件
        if os.path.exists(test_file):
            os.remove(test_file)

def test_pdf_loaders():
    """
    测试所有PDF加载器功能
    """
    logger.info("开始测试PDF加载器功能...")
    
    test_basic_pdf_loader()
    test_advanced_features()
    test_advanced_pdf_loader()
    
    logger.info("PDF加载器功能测试完成！")

if __name__ == "__main__":
    test_pdf_loaders()
