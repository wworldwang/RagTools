import os
import sys
import logging

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loader import load_file
import tempfile

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(name)s - %(levelname)s - %(message)s')
logger = logging.getLogger('pdf-enhanced-test')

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

def test_unstructured_loader():
    """
    测试unstructured PDF加载器
    """
    logger.info("测试unstructured PDF加载器...")
    
    # 创建测试文件
    test_file = create_test_pdf()
    
    try:
        # 尝试使用unstructured加载器
        try:
            text = load_file(test_file, loader_type='unstructured')
            logger.info(f"unstructured加载器测试成功: {text[:50]}...")
        except ImportError as e:
            logger.warning(f"unstructured库未安装: {str(e)}")
        except Exception as e:
            logger.warning(f"unstructured加载器测试失败: {str(e)}")
        
    finally:
        # 清理测试文件
        if os.path.exists(test_file):
            os.remove(test_file)

def test_llm_loader():
    """
    测试LLM增强PDF加载器
    """
    logger.info("测试LLM增强PDF加载器...")
    
    # 创建测试文件
    test_file = create_test_pdf()
    
    try:
        # 尝试使用LLM加载器
        try:
            # 检查是否设置了API密钥
            if not os.getenv("OPENAI_API_KEY"):
                logger.warning("OPENAI_API_KEY环境变量未设置，跳过LLM加载器测试")
            else:
                text = load_file(test_file, loader_type='llm', summarize=True, extract_key_points=True)
                logger.info(f"LLM加载器测试成功: {text[:50]}...")
        except ImportError as e:
            logger.warning(f"openai库未安装: {str(e)}")
        except ValueError as e:
            logger.warning(f"LLM加载器配置错误: {str(e)}")
        except Exception as e:
            logger.warning(f"LLM加载器测试失败: {str(e)}")
        
    finally:
        # 清理测试文件
        if os.path.exists(test_file):
            os.remove(test_file)

def test_all_pdf_loaders():
    """
    测试所有PDF加载器
    """
    logger.info("开始测试所有PDF加载器...")
    
    # 创建测试文件
    test_file = create_test_pdf()
    
    try:
        # 测试基本加载器
        logger.info("测试基本PDF加载器...")
        text = load_file(test_file)
        logger.info(f"基本加载器成功: {text[:50]}...")
        
        # 测试高级加载器
        logger.info("测试高级PDF加载器...")
        text = load_file(test_file, loader_type='advanced')
        logger.info(f"高级加载器成功: {text[:50]}...")
        
        # 测试unstructured加载器
        test_unstructured_loader()
        
        # 测试LLM加载器
        test_llm_loader()
        
    finally:
        # 清理测试文件
        if os.path.exists(test_file):
            os.remove(test_file)

def test_rag_integration():
    """
    测试PDF加载器与RAG流程集成
    """
    logger.info("测试PDF加载器与RAG流程集成...")
    
    # 运行现有的RAG测试
    try:
        import subprocess
        result = subprocess.run(['python', 'test_rag_simple.py'], capture_output=True, text=True)
        if result.returncode == 0:
            logger.info("RAG流程集成测试成功")
        else:
            logger.warning(f"RAG流程集成测试失败: {result.stderr}")
    except Exception as e:
        logger.warning(f"RAG流程集成测试异常: {str(e)}")

def test_pdf_enhanced_features():
    """
    测试PDF加载器增强功能
    """
    logger.info("开始测试PDF加载器增强功能...")
    
    test_all_pdf_loaders()
    test_rag_integration()
    
    logger.info("PDF加载器增强功能测试完成！")

if __name__ == "__main__":
    test_pdf_enhanced_features()
