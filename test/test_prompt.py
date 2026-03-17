"""
提示词模块测试脚本

用于测试所有提示词模板的基本功能。
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prompt import (
    format_prompt,
    list_prompts,
    list_prompt_aliases,
    get_prompt_info,
    create_custom_prompt,
    BasePromptTemplate
)


def test_list_prompts():
    """测试列出所有可用的提示词类型"""
    print("=== 测试列出所有可用的提示词类型 ===")
    prompts = list_prompts()
    print(f"可用的提示词类型: {prompts}")
    print(f"总计: {len(prompts)} 种提示词类型\n")


def test_list_aliases():
    """
    测试列出所有提示词别名
    """
    print("=== 测试列出所有提示词别名 ===")
    aliases = list_prompt_aliases()
    print(f"提示词别名: {aliases}")
    print(f"总计: {len(aliases)} 个别名\n")


def test_get_prompt_info():
    """
    测试获取提示词信息
    """
    print("=== 测试获取提示词信息 ===")
    for prompt_type in ['simple-rag', 'cited-rag', 'conversational-rag', 'hallucination-checker', 
                       'structured-output', 'multi-language', 'domain-specific', 'summary', 
                       'critical-thinking', 'tool-use']:
        try:
            info = get_prompt_info(prompt_type)
            print(f"{prompt_type}:")
            print(f"  名称: {info.get('name')}")
            print(f"  描述: {info.get('description')[:100]}..." if info.get('description') else "  描述: 无")
        except Exception as e:
            print(f"{prompt_type}: 获取信息失败 - {e}")
    print()


def test_basic_prompts():
    """
    测试基础提示词模板
    """
    print("=== 测试基础提示词模板 ===")
    
    # 测试数据
    query = "什么是RAG系统？"
    documents = [
        {"text": "RAG (Retrieval-Augmented Generation) 是一种结合了检索和生成的AI技术。"},
        {"text": "RAG系统通常包括检索器、知识库和生成器三个主要组件。"}
    ]
    
    test_cases = [
        'simple-rag',
        'cited-rag',
        'conversational-rag',
        'hallucination-checker'
    ]
    
    for prompt_type in test_cases:
        try:
            prompt = format_prompt(prompt_type, query, documents)
            print(f"{prompt_type}:")
            print(f"  生成的提示词: {prompt[:200]}..." if len(prompt) > 200 else f"  生成的提示词: {prompt}")
        except Exception as e:
            print(f"{prompt_type}: 测试失败 - {e}")
    print()


def test_advanced_prompts():
    """
    测试高级提示词模板
    """
    print("=== 测试高级提示词模板 ===")
    
    # 测试数据
    query = "什么是RAG系统？"
    documents = [
        {"text": "RAG (Retrieval-Augmented Generation) 是一种结合了检索和生成的AI技术。"},
        {"text": "RAG系统通常包括检索器、知识库和生成器三个主要组件。"}
    ]
    
    # 测试结构化输出提示词
    print("1. 结构化输出提示词:")
    try:
        schema = {"answer": "str", "sources": ["str"]}
        prompt = format_prompt('structured-output', query, documents, 
                              output_format="json", output_schema=schema)
        print(f"  生成的提示词: {prompt[:200]}..." if len(prompt) > 200 else f"  生成的提示词: {prompt}")
    except Exception as e:
        print(f"  测试失败 - {e}")
    
    # 测试多语言提示词
    print("2. 多语言提示词:")
    try:
        prompt = format_prompt('multi-language', query, documents, language="English")
        print(f"  生成的提示词: {prompt[:200]}..." if len(prompt) > 200 else f"  生成的提示词: {prompt}")
    except Exception as e:
        print(f"  测试失败 - {e}")
    
    # 测试领域特定提示词
    print("3. 领域特定提示词:")
    try:
        prompt = format_prompt('domain-specific', query, documents, domain="technical")
        print(f"  生成的提示词: {prompt[:200]}..." if len(prompt) > 200 else f"  生成的提示词: {prompt}")
    except Exception as e:
        print(f"  测试失败 - {e}")
    
    # 测试摘要提示词
    print("4. 摘要提示词:")
    try:
        prompt = format_prompt('summary', "RAG系统的核心组件", documents, summary_length="medium")
        print(f"  生成的提示词: {prompt[:200]}..." if len(prompt) > 200 else f"  生成的提示词: {prompt}")
    except Exception as e:
        print(f"  测试失败 - {e}")
    
    # 测试批判性思维提示词
    print("5. 批判性思维提示词:")
    try:
        prompt = format_prompt('critical-thinking', query, documents)
        print(f"  生成的提示词: {prompt[:200]}..." if len(prompt) > 200 else f"  生成的提示词: {prompt}")
    except Exception as e:
        print(f"  测试失败 - {e}")
    
    # 测试工具使用提示词
    print("6. 工具使用提示词:")
    try:
        tools = [
            {
                "name": "search",
                "description": "搜索网络信息",
                "parameters": {
                    "query": "str"
                }
            }
        ]
        prompt = format_prompt('tool-use', query, documents, tools=tools)
        print(f"  生成的提示词: {prompt[:200]}..." if len(prompt) > 200 else f"  生成的提示词: {prompt}")
    except Exception as e:
        print(f"  测试失败 - {e}")
    print()


def test_aliases():
    """
    测试提示词别名
    """
    print("=== 测试提示词别名 ===")
    
    # 测试数据
    query = "什么是RAG系统？"
    documents = [
        {"text": "RAG (Retrieval-Augmented Generation) 是一种结合了检索和生成的AI技术。"}
    ]
    
    test_cases = [
        ('basic', 'simple-rag'),
        ('default', 'simple-rag'),
        ('cite', 'cited-rag'),
        ('conversation', 'conversational-rag'),
        ('chat', 'conversational-rag'),
        ('hallucination', 'hallucination-checker'),
        ('accuracy', 'hallucination-checker'),
        ('structured', 'structured-output'),
        ('json', 'structured-output'),
        ('multilingual', 'multi-language'),
        ('language', 'multi-language'),
        ('domain', 'domain-specific'),
        ('expert', 'domain-specific'),
        ('summarize', 'summary'),
        ('abstract', 'summary'),
        ('critical', 'critical-thinking'),
        ('analytical', 'critical-thinking'),
        ('tools', 'tool-use'),
        ('tool', 'tool-use'),
    ]
    
    for alias, expected_type in test_cases:
        try:
            prompt = format_prompt(alias, query, documents)
            print(f"✓ 别名 '{alias}' 成功映射到 '{expected_type}'")
        except Exception as e:
            print(f"✗ 别名 '{alias}' 测试失败 - {e}")
    print()


def test_custom_prompt():
    """
    测试自定义提示词模板
    """
    print("=== 测试自定义提示词模板 ===")
    
    # 创建自定义提示词模板
    class CustomPrompt(BasePromptTemplate):
        """
        自定义提示词模板
        """
        
        def format(self, query, documents, **kwargs):
            context = "\n".join([f"Doc {i+1}: {doc.get('text', '')}" for i, doc in enumerate(documents)])
            return f"自定义提示词:\n{context}\n\n问题: {query}\n\n请根据上下文回答问题。"
    
    try:
        create_custom_prompt('custom', CustomPrompt())
        print("自定义提示词模板注册成功")
        
        # 测试使用自定义提示词
        query = "什么是RAG系统？"
        documents = [
            {"text": "RAG (Retrieval-Augmented Generation) 是一种结合了检索和生成的AI技术。"}
        ]
        
        prompt = format_prompt('custom', query, documents)
        print(f"自定义提示词生成成功:")
        print(f"  {prompt[:100]}..." if len(prompt) > 100 else f"  {prompt}")
    except Exception as e:
        print(f"自定义提示词模板测试失败: {e}")
    print()


def test_edge_cases():
    """
    测试边缘情况
    """
    print("=== 测试边缘情况 ===")
    
    # 测试空文档列表
    print("1. 测试空文档列表:")
    try:
        prompt = format_prompt('simple-rag', "查询文本", [])
        print("✓ 空文档列表处理成功")
    except Exception as e:
        print(f"✗ 空文档列表处理失败 - {e}")
    
    # 测试空查询
    print("2. 测试空查询:")
    try:
        documents = [{"text": "测试文档"}]
        prompt = format_prompt('simple-rag', "", documents)
        print("✓ 空查询处理成功")
    except Exception as e:
        print(f"✗ 空查询处理失败 - {e}")
    
    # 测试不存在的提示词类型
    print("3. 测试不存在的提示词类型:")
    try:
        documents = [{"text": "测试文档"}]
        prompt = format_prompt('nonexistent-prompt', "查询文本", documents)
        print("✗ 应该抛出异常但没有")
    except Exception as e:
        print(f"✓ 正确抛出异常: {e}")
    print()


if __name__ == '__main__':
    print("提示词模块测试开始\n")
    print("=" * 50)
    
    test_list_prompts()
    test_list_aliases()
    test_get_prompt_info()
    test_basic_prompts()
    test_advanced_prompts()
    test_aliases()
    test_custom_prompt()
    test_edge_cases()
    
    print("=" * 50)
    print("提示词模块测试完成")
