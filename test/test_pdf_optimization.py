#!/usr/bin/env python3
# 测试PDF加载器优化

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loader.pdf_loaders import get_pdf_loader, load_pdf
import time

def test_loader_initialization():
    """测试加载器初始化"""
    print("=== Testing Loader Initialization ===")
    
    # 测试基本加载器
    try:
        loader = get_pdf_loader('basic')
        print("✓ Basic loader initialized successfully")
    except Exception as e:
        print(f"✗ Basic loader failed: {e}")
    
    # 测试高级加载器
    try:
        loader = get_pdf_loader('advanced')
        print("✓ Advanced loader initialized successfully")
    except Exception as e:
        print(f"✗ Advanced loader failed: {e}")
    
    # 测试unstructured加载器
    try:
        loader = get_pdf_loader('unstructured')
        print("✓ Unstructured loader initialized successfully")
    except Exception as e:
        print(f"✗ Unstructured loader failed: {e}")
    
    # 测试LLM加载器
    try:
        loader = get_pdf_loader('llm', api_key='test_key')
        print("✓ LLM loader initialized successfully")
    except Exception as e:
        print(f"✗ LLM loader failed: {e}")
    
    print()

def test_load_pdf_function():
    """测试load_pdf函数"""
    print("=== Testing load_pdf Function ===")
    
    # 测试函数导入
    try:
        from loader.pdf_loaders import load_pdf
        print("✓ load_pdf function imported successfully")
    except Exception as e:
        print(f"✗ load_pdf function import failed: {e}")
    
    print()

def test_memory_management():
    """测试内存管理功能"""
    print("=== Testing Memory Management ===")
    
    # 测试内存检查函数
    try:
        loader = get_pdf_loader('basic')
        memory_usage = loader._check_memory_usage()
        print(f"✓ Memory usage check successful: {memory_usage} bytes")
    except Exception as e:
        print(f"✗ Memory usage check failed: {e}")
    
    print()

def test_streaming_functionality():
    """测试流式处理功能"""
    print("=== Testing Streaming Functionality ===")
    
    # 测试流式处理方法
    try:
        loader = get_pdf_loader('basic')
        # 检查是否有流式处理方法
        if hasattr(loader, '_stream_load'):
            print("✓ Streaming functionality available")
        else:
            print("✗ Streaming functionality missing")
    except Exception as e:
        print(f"✗ Streaming test failed: {e}")
    
    print()

def test_cache_functionality():
    """测试缓存功能"""
    print("=== Testing Cache Functionality ===")
    
    try:
        from loader.pdf_loaders import pdf_cache
        if pdf_cache:
            print("✓ Cache functionality available")
        else:
            print("✗ Cache functionality missing")
    except Exception as e:
        print(f"✗ Cache test failed: {e}")
    
    print()

def main():
    """主测试函数"""
    print("PDF Loader Optimization Test Suite")
    print("=" * 50)
    
    start_time = time.time()
    
    test_loader_initialization()
    test_load_pdf_function()
    test_memory_management()
    test_streaming_functionality()
    test_cache_functionality()
    
    end_time = time.time()
    
    print("=" * 50)
    print(f"Test completed in {end_time - start_time:.2f} seconds")
    print("PDF loader optimization test finished!")

if __name__ == "__main__":
    main()
