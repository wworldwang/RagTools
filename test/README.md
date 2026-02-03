# 测试文档

本文档描述RAG工具的测试脚本和运行方法。

## 测试文件列表

### LLM测试
- `test_llm.py` - 测试所有大语言模型的功能

### Prompt测试
- `test_prompt.py` - 测试所有提示词模板的功能

### Loader测试
- `test_loader.py` - 测试文档加载器
- `test_pdf_loader.py` - 测试PDF文档加载器

### Splitter测试
- `test_splitters.py` - 测试文本分割器
- `test_new_splitters.py` - 测试新增的文本分割器
- `test_all_new_splitters.py` - 测试所有新增的文本分割器

### Reranker测试
- `test_all_rerankers.py` - 测试所有重排序器

### Vector Store测试
- `test_vector_stores.py` - 测试向量数据库

### RAG测试
- `test_rag.py` - 测试RAG系统
- `test_rag_simple.py` - 测试简单RAG系统

### PDF优化测试
- `test_pdf_optimization.py` - 测试PDF优化功能
- `test_pdf_enhanced.py` - 测试PDF增强功能

### 模块拆分测试
- `test_split_modules.py` - 测试模块拆分功能

## 运行测试

### 运行单个测试
```bash
python test/test_llm.py
python test/test_prompt.py
```

### 运行所有测试
```bash
python test/run_all_tests.py
```

## 测试结构

```
test/
├── __init__.py              # 模块初始化文件
├── run_all_tests.py         # 运行所有测试的脚本
├── test_llm.py            # LLM测试
├── test_prompt.py          # Prompt测试
├── test_loader.py          # Loader测试
├── test_pdf_loader.py      # PDF Loader测试
├── test_splitters.py      # Splitter测试
├── test_new_splitters.py  # 新Splitter测试
├── test_all_new_splitters.py  # 所有新Splitter测试
├── test_all_rerankers.py  # Reranker测试
├── test_vector_stores.py   # Vector Store测试
├── test_rag.py           # RAG测试
├── test_rag_simple.py     # 简单RAG测试
├── test_pdf_optimization.py  # PDF优化测试
├── test_pdf_enhanced.py   # PDF增强测试
└── test_split_modules.py  # 模块拆分测试
```

## 测试最佳实践

1. **独立运行**：每个测试脚本应该能够独立运行
2. **清晰输出**：测试结果应该清晰易读
3. **错误处理**：测试应该能够优雅地处理错误
4. **覆盖全面**：测试应该覆盖主要功能点
5. **快速执行**：测试应该尽可能快速执行

## 添加新测试

1. 在test目录下创建新的测试文件，命名为`test_*.py`
2. 确保测试文件可以独立运行
3. 在本文件中添加测试说明
4. 更新`run_all_tests.py`（如果需要）
