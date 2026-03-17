"""
LLM模块测试脚本

用于测试所有LLM实现的基本功能。
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from llm import create_llm, list_llms, get_llm_info, register_custom_llm, BaseLLM


def test_list_llms():
    """测试列出所有可用的LLM类型"""
    print("=== 测试列出所有可用的LLM类型 ===")
    llms = list_llms()
    print(f"可用的LLM类型: {llms}")
    print(f"总计: {len(llms)} 种LLM类型\n")


def test_get_llm_info():
    """测试获取LLM信息"""
    print("=== 测试获取LLM信息 ===")
    for llm_type in ['openai', 'anthropic', 'google', 'huggingface', 'local', 'azure', 'cohere', 'mistral', 'together']:
        try:
            info = get_llm_info(llm_type)
            print(f"{llm_type}: {info}")
        except Exception as e:
            print(f"{llm_type}: 获取信息失败 - {e}")
    print()


def test_custom_llm():
    """测试自定义LLM注册"""
    print("=== 测试自定义LLM注册 ===")
    
    class TestLLM(BaseLLM):
        """测试用的自定义LLM"""
        
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
        
        def chat(self, messages, **kwargs):
            return "Test response"
        
        def generate(self, prompt, **kwargs):
            return "Test response"
        
        async def achat(self, messages, **kwargs):
            return "Test response"
        
        async def agenerate(self, prompt, **kwargs):
            return "Test response"
    
    try:
        register_custom_llm('test', TestLLM)
        print("自定义LLM注册成功")
        
        llm = create_llm('test')
        response = llm.generate("Hello")
        print(f"测试响应: {response}")
        
        llms = list_llms()
        if 'test' in llms:
            print("自定义LLM已添加到列表中")
    except Exception as e:
        print(f"自定义LLM测试失败: {e}")
    print()


def test_factory_pattern():
    """测试工厂模式"""
    print("=== 测试工厂模式 ===")
    
    test_cases = [
        ('openai', {'model': 'gpt-3.5-turbo'}),
        ('gpt', {'model': 'gpt-4'}),
        ('anthropic', {'model': 'claude-3-sonnet-20240229'}),
        ('claude', {'model': 'claude-3-opus-20240229'}),
        ('google', {'model': 'gemini-1.5-pro'}),
        ('gemini', {'model': 'gemini-1.0-pro'}),
        ('huggingface', {'model_name': 'mistralai/Mistral-7B-Instruct-v0.1'}),
        ('hf', {'model_name': 'meta-llama/Llama-2-7b-hf'}),
        ('azure', {'model': 'gpt-35-turbo'}),
        ('cohere', {'model': 'command'}),
        ('mistral', {'model': 'mistral-medium'}),
        ('together', {'model': 'mistralai/Mixtral-8x7B-Instruct-v0.1'}),
    ]
    
    for llm_type, kwargs in test_cases:
        try:
            llm = create_llm(llm_type, **kwargs)
            print(f"✓ 成功创建 {llm_type} LLM")
        except Exception as e:
            print(f"✗ 创建 {llm_type} LLM 失败: {e}")
    print()


def test_invalid_llm_type():
    """测试无效的LLM类型"""
    print("=== 测试无效的LLM类型 ===")
    try:
        llm = create_llm('invalid_llm_type')
        print("✗ 应该抛出异常但没有")
    except ValueError as e:
        print(f"✓ 正确抛出异常: {e}")
    except Exception as e:
        print(f"✗ 抛出了意外的异常: {e}")
    print()


def test_module_imports():
    """测试模块导入"""
    print("=== 测试模块导入 ===")
    
    try:
        from llm import (
            BaseLLM,
            OpenAILLM,
            AnthropicLLM,
            GoogleGeminiLLM,
            HuggingFaceLLM,
            LlamaCppLLM,
            AzureOpenAILLM,
            CohereLLM,
            MistralLLM,
            TogetherLLM,
            LLMFactory,
            LLMRegistry,
            create_llm,
            get_llm_instance,
            list_llms,
            get_llm_info,
            register_custom_llm
        )
        print("✓ 所有模块导入成功")
    except ImportError as e:
        print(f"✗ 模块导入失败: {e}")
    print()


if __name__ == '__main__':
    print("LLM模块测试开始\n")
    print("=" * 50)
    
    test_list_llms()
    test_get_llm_info()
    test_custom_llm()
    test_factory_pattern()
    test_invalid_llm_type()
    test_module_imports()
    
    print("=" * 50)
    print("LLM模块测试完成")
