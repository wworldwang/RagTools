"""
测试所有新的分块策略
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chunks.splitters import (
    TableSplitter,
    QuestionAnswerSplitter,
    LogSplitter,
    XMLSplitter,
    JSONSplitter
)
from chunks.chunkers import split_text

def test_table_splitter():
    print("\n=== 测试 TableSplitter ===")
    
    test_table = """| 姓名 | 年龄 | 职业 |
|------|------|------|
| 张三 | 25 | 工程师 |
| 李四 | 30 | 设计师 |
| 王五 | 28 | 产品经理 |
| 赵六 | 35 | 销售经理 |
| 孙七 | 27 | 数据分析师 |
| 周八 | 32 | 运营专员 |"""
    
    splitter = TableSplitter(chunk_size=150, chunk_overlap=20, preserve_headers=True)
    chunks = splitter.split(test_table)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}):")
        print(chunk[:100] + "..." if len(chunk) > 100 else chunk)
        print()

def test_qa_splitter():
    print("\n=== 测试 QuestionAnswerSplitter ===")
    
    test_qa = """Q: 什么是Python？
A: Python是一种高级编程语言，由Guido van Rossum于1991年创建。

Q: Python有哪些特点？
A: Python具有简单易学、语法清晰、功能强大、可扩展性强等特点。

Q: Python主要用于哪些领域？
A: Python广泛应用于Web开发、数据分析、人工智能、自动化脚本、科学计算等领域。

Q: 如何学习Python？
A: 学习Python可以从基础语法开始，然后学习常用库和框架，通过实际项目练习来提高。

Q: Python有哪些流行的框架？
A: Python流行的框架包括Django、Flask、FastAPI（Web开发），NumPy、Pandas（数据分析），TensorFlow、PyTorch（机器学习）等。"""
    
    splitter = QuestionAnswerSplitter(chunk_size=200, chunk_overlap=30, preserve_qa_pairs=True)
    chunks = splitter.split(test_qa)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}):")
        print(chunk[:100] + "..." if len(chunk) > 100 else chunk)
        print()

def test_log_splitter():
    print("\n=== 测试 LogSplitter ===")
    
    test_log = """2024-01-15 10:23:45 [INFO] Application started
2024-01-15 10:23:46 [INFO] Loading configuration from config.yaml
2024-01-15 10:23:47 [INFO] Database connection established
2024-01-15 10:23:48 [DEBUG] Query executed: SELECT * FROM users
2024-01-15 10:23:49 [INFO] User authentication successful
2024-01-15 10:23:50 [WARN] Slow query detected: 2.5 seconds
2024-01-15 10:23:51 [ERROR] Failed to connect to external API
2024-01-15 10:23:52 [INFO] Retrying connection...
2024-01-15 10:23:53 [INFO] Connection successful
2024-01-15 10:23:54 [INFO] Request processed successfully
2024-01-15 10:23:55 [INFO] Response sent to client"""
    
    splitter = LogSplitter(chunk_size=200, chunk_overlap=30, preserve_log_entries=True)
    chunks = splitter.split(test_log)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}):")
        print(chunk[:100] + "..." if len(chunk) > 100 else chunk)
        print()

def test_xml_splitter():
    print("\n=== 测试 XMLSplitter ===")
    
    test_xml = """<?xml version="1.0" encoding="UTF-8"?>
<root>
    <user id="1">
        <name>张三</name>
        <age>25</age>
        <occupation>工程师</occupation>
    </user>
    <user id="2">
        <name>李四</name>
        <age>30</age>
        <occupation>设计师</occupation>
    </user>
    <user id="3">
        <name>王五</name>
        <age>28</age>
        <occupation>产品经理</occupation>
    </user>
</root>"""
    
    splitter = XMLSplitter(chunk_size=200, chunk_overlap=30, preserve_tags=True)
    chunks = splitter.split(test_xml)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}):")
        print(chunk[:100] + "..." if len(chunk) > 100 else chunk)
        print()

def test_json_splitter():
    print("\n=== 测试 JSONSplitter ===")
    
    test_json = """{
    "users": [
        {
            "id": 1,
            "name": "张三",
            "age": 25,
            "occupation": "工程师",
            "skills": ["Python", "Java", "JavaScript"]
        },
        {
            "id": 2,
            "name": "李四",
            "age": 30,
            "occupation": "设计师",
            "skills": ["Photoshop", "Illustrator", "Figma"]
        },
        {
            "id": 3,
            "name": "王五",
            "age": 28,
            "occupation": "产品经理",
            "skills": ["需求分析", "原型设计", "项目管理"]
        }
    ],
    "metadata": {
        "total": 3,
        "created_at": "2024-01-15",
        "updated_at": "2024-01-15"
    }
}"""
    
    splitter = JSONSplitter(chunk_size=200, chunk_overlap=30, preserve_structure=True)
    chunks = splitter.split(test_json)
    print(f"分割成 {len(chunks)} 个块")
    for i, chunk in enumerate(chunks):
        print(f"块 {i+1} (长度: {len(chunk)}):")
        print(chunk[:100] + "..." if len(chunk) > 100 else chunk)
        print()

def test_split_text_function():
    print("\n=== 测试 split_text 函数 ===")
    
    test_table = """| 姓名 | 年龄 | 职业 |
|------|------|------|
| 张三 | 25 | 工程师 |
| 李四 | 30 | 设计师 |"""
    
    test_qa = """Q: 什么是Python？
A: Python是一种高级编程语言。"""
    
    test_log = """2024-01-15 10:23:45 [INFO] Application started
2024-01-15 10:23:46 [INFO] Loading configuration"""
    
    test_xml = """<?xml version="1.0"?><root><user><name>张三</name></user></root>"""
    
    test_json = """{"name": "张三", "age": 25}"""
    
    chunks = split_text(test_table, 'table', chunk_size=150, chunk_overlap=20)
    print(f"Table分块器: {len(chunks)} 个块")
    
    chunks = split_text(test_qa, 'qa', chunk_size=200, chunk_overlap=30)
    print(f"QA分块器: {len(chunks)} 个块")
    
    chunks = split_text(test_log, 'log', chunk_size=200, chunk_overlap=30)
    print(f"Log分块器: {len(chunks)} 个块")
    
    chunks = split_text(test_xml, 'xml', chunk_size=200, chunk_overlap=30)
    print(f"XML分块器: {len(chunks)} 个块")
    
    chunks = split_text(test_json, 'json', chunk_size=200, chunk_overlap=30)
    print(f"JSON分块器: {len(chunks)} 个块")

if __name__ == "__main__":
    print("开始测试所有新的分块策略...")
    
    test_table_splitter()
    test_qa_splitter()
    test_log_splitter()
    test_xml_splitter()
    test_json_splitter()
    test_split_text_function()
    
    print("\n测试完成！")
