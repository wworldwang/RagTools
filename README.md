# RAG-Tools 使用指南

RAG-Tools 是一个功能完整的检索增强生成（RAG）工具库，提供从文档加载、分块、嵌入、检索到生成的完整解决方案。

## 目录

- [安装](#安装)
- [快速开始](#快速开始)
- [模块详解](#模块详解)
- [高级用法](#高级用法)
- [API 参考](#api-参考)

## 安装

### 环境要求

- Python 3.8+
- pip 或 conda

### 安装依赖

```bash
pip install -r requirements.txt
```

### 可选依赖

根据需要安装特定的向量数据库客户端：

```bash
# Pinecone
pip install pinecone-client

# Qdrant
pip install qdrant-client

# Milvus
pip install pymilvus

# Weaviate
pip install weaviate-client

# Redis
pip install redis

# Elasticsearch
pip install elasticsearch
```

## 快速开始

### 1. 基础 RAG 流程

```python
from loader import PDFLoader
from chunks import TokenSplitter
from embedding import OpenAIEmbedder
from vector import ChromaStore
from retriever import VectorRetriever
from llm import OpenAILLM
from prompt import SimpleRAGPrompt

# 1. 加载文档
loader = PDFLoader()
documents = loader.load("document.pdf")

# 2. 分块
splitter = TokenSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split(documents)

# 3. 创建嵌入
embedder = OpenAIEmbedder(api_key="your-api-key")
embeddings = [embedder.embed(chunk['text']) for chunk in chunks]

# 4. 存储到向量数据库
store = ChromaStore(persist_directory="./chroma_db")
store.add(
    texts=[chunk['text'] for chunk in chunks],
    embeddings=embeddings,
    metadatas=[chunk['metadata'] for chunk in chunks]
)

# 5. 检索
retriever = VectorRetriever(embedder=embedder, vector_store=store)
results = retriever.retrieve("你的查询问题", top_k=5)

# 6. 生成回答
llm = OpenAILLM(api_key="your-api-key")
prompt = SimpleRAGPrompt()

context = "\n".join([r['text'] for r in results])
response = llm.chat(prompt.format(context=context, query="你的查询问题"))
print(response)
```

### 2. 使用工厂方法

```python
from loader import create_loader
from chunks import create_splitter
from embedding import create_embedder
from vector import create_store
from retriever import create_retriever
from llm import create_llm
from reranker import create_reranker

# 创建各组件
loader = create_loader('pdf')
splitter = create_splitter('token', chunk_size=500)
embedder = create_embedder('openai', api_key="your-api-key")
store = create_store('chroma', persist_directory="./chroma_db")
retriever = create_retriever('vector', embedder=embedder, vector_store=store)
reranker = create_reranker('mmr')
llm = create_llm('openai', api_key="your-api-key")
```

## 模块详解

### 文档加载器 (loader)

支持多种文档格式：

| 加载器 | 说明 |
|--------|------|
| `PDFLoader` | PDF 文档加载 |
| `WordLoader` | Word 文档加载 |
| `PPTLoader` | PowerPoint 文档加载 |
| `TextLoader` | 纯文本加载 |
| `WebLoader` | 网页内容加载 |
| `DataLoader` | 结构化数据加载 |

```python
from loader import PDFLoader, WordLoader, WebLoader

# PDF 加载
pdf_loader = PDFLoader()
pdf_docs = pdf_loader.load("document.pdf")

# Word 加载
word_loader = WordLoader()
word_docs = word_loader.load("document.docx")

# 网页加载
web_loader = WebLoader()
web_docs = web_loader.load("https://example.com")
```

### 文本分块器 (chunks)

提供多种分块策略：

| 分块器 | 说明 |
|--------|------|
| `TokenSplitter` | 基于 Token 数量分块 |
| `FixedSizeSplitter` | 固定大小分块 |
| `MarkdownSplitter` | Markdown 结构分块 |
| `HTMLSplitter` | HTML 结构分块 |
| `CodeSplitter` | 代码结构分块 |
| `SmartSplitter` | 智能语义分块 |
| `HierarchicalSplitter` | 层次化分块 |
| `TableSplitter` | 表格分块 |
| `JSONSplitter` | JSON 结构分块 |
| `XMLSplitter` | XML 结构分块 |

```python
from chunks import TokenSplitter, MarkdownSplitter, CodeSplitter

# Token 分块
token_splitter = TokenSplitter(chunk_size=500, chunk_overlap=50)
chunks = token_splitter.split(documents)

# Markdown 分块
md_splitter = MarkdownSplitter(max_chunk_size=1000)
md_chunks = md_splitter.split(markdown_documents)

# 代码分块
code_splitter = CodeSplitter(language="python", max_lines=100)
code_chunks = code_splitter.split(code_documents)
```

### 嵌入模型 (embedding)

支持多种嵌入模型：

| 嵌入器 | 说明 |
|--------|------|
| `OpenAIEmbedder` | OpenAI 嵌入模型 |
| `HuggingFaceEmbedder` | HuggingFace 模型 |
| `SentenceTransformersEmbedder` | Sentence Transformers |

```python
from embedding import OpenAIEmbedder, HuggingFaceEmbedder

# OpenAI 嵌入
openai_embedder = OpenAIEmbedder(
    model="text-embedding-ada-002",
    api_key="your-api-key"
)

# HuggingFace 嵌入
hf_embedder = HuggingFaceEmbedder(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)
```

### 向量存储 (vector)

支持多种向量数据库：

| 存储类型 | 说明 |
|----------|------|
| `ChromaStore` | Chroma 本地向量数据库 |
| `FAISSStore` | Facebook FAISS |
| `PineconeStore` | Pinecone 云服务 |
| `QdrantStore` | Qdrant 向量数据库 |
| `MilvusStore` | Milvus 向量数据库 |
| `WeaviateStore` | Weaviate 向量数据库 |
| `ElasticsearchStore` | Elasticsearch 向量搜索 |
| `RedisStore` | Redis 向量存储 |
| `MemoryStore` | 内存向量存储 |

```python
from vector import ChromaStore, FAISSStore, PineconeStore

# Chroma
chroma = ChromaStore(persist_directory="./chroma_db")

# FAISS
faiss = FAISSStore(dimension=1536, index_path="./faiss.index")

# Pinecone
pinecone = PineconeStore(
    api_key="your-pinecone-key",
    environment="us-west1-gcp",
    index_name="my-index"
)
```

### 检索器 (retriever)

提供多种检索策略：

| 检索器 | 说明 |
|--------|------|
| `VectorRetriever` | 向量相似度检索 |
| `BM25Retriever` | BM25 关键词检索 |
| `TFIDFRetriever` | TF-IDF 检索 |
| `HybridRetriever` | 混合检索（向量+关键词） |
| `FusionRetriever` | 多检索器融合 |
| `MMRRetriever` | 最大边际相关性检索 |
| `ColBERTRetriever` | ColBERT 检索 |
| `DPRRetriever` | 密集段落检索 |
| `CrossEncoderRetriever` | Cross-Encoder 重排序检索 |

```python
from retriever import (
    VectorRetriever, BM25Retriever, HybridRetriever,
    FusionRetriever, MMRRetriever
)

# 向量检索
vector_retriever = VectorRetriever(embedder=embedder, vector_store=store)

# BM25 检索
bm25_retriever = BM25Retriever(documents=chunks)

# 混合检索
hybrid_retriever = HybridRetriever(
    embedder=embedder,
    vector_store=store,
    vector_weight=0.7,
    keyword_weight=0.3
)

# 融合检索
fusion_retriever = FusionRetriever(
    retrievers=[vector_retriever, bm25_retriever],
    weights=[0.6, 0.4],
    fusion_method='rrf'
)

# MMR 检索（平衡相关性和多样性）
mmr_retriever = MMRRetriever(
    embedder=embedder,
    vector_store=store,
    lambda_param=0.5
)
```

### 重排序器 (reranker)

提供多种重排序策略：

| 重排序器 | 说明 |
|----------|------|
| `CrossEncoderReranker` | Cross-Encoder 重排序 |
| `CohereReranker` | Cohere API 重排序 |
| `LLMReranker` | 大模型重排序 |
| `MMRReranker` | MMR 重排序 |
| `DiversityReranker` | 多样性重排序 |
| `SemanticReranker` | 语义重排序 |
| `MultiCriteriaReranker` | 多准则重排序 |

```python
from reranker import (
    CrossEncoderReranker, CohereReranker, 
    MMRReranker, DiversityReranker
)

# Cross-Encoder 重排序
ce_reranker = CrossEncoderReranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

# Cohere 重排序
cohere_reranker = CohereReranker(api_key="your-cohere-key")

# MMR 重排序
mmr_reranker = MMRReranker(lambda_param=0.5)

# 使用重排序器
reranked = reranker.rerank(
    query="你的查询",
    documents=initial_results,
    top_k=5
)
```

### 大语言模型 (llm)

支持多种大语言模型：

| LLM | 说明 |
|-----|------|
| `OpenAILLM` | OpenAI GPT 系列 |
| `AnthropicLLM` | Anthropic Claude 系列 |
| `GoogleGeminiLLM` | Google Gemini |
| `AzureOpenAILLM` | Azure OpenAI |
| `CohereLLM` | Cohere 模型 |
| `MistralLLM` | Mistral AI |
| `TogetherLLM` | Together AI |
| `HuggingFaceLLM` | HuggingFace 模型 |
| `LlamaCppLLM` | 本地 Llama.cpp 模型 |

```python
from llm import OpenAILLM, AnthropicLLM, GoogleGeminiLLM

# OpenAI
openai_llm = OpenAILLM(
    model="gpt-4",
    api_key="your-openai-key"
)

# Anthropic Claude
claude_llm = AnthropicLLM(
    model="claude-3-opus-20240229",
    api_key="your-anthropic-key"
)

# Google Gemini
gemini_llm = GoogleGeminiLLM(
    model="gemini-pro",
    api_key="your-google-key"
)

# 异步调用
response = await llm.achat(messages)
```

### 提示词模板 (prompt)

提供多种提示词模板：

| 模板 | 说明 |
|------|------|
| `SimpleRAGPrompt` | 简单 RAG 提示 |
| `CitedRAGPrompt` | 带引用的 RAG 提示 |
| `ConversationalRAGPrompt` | 对话式 RAG 提示 |
| `HallucinationCheckerPrompt` | 幻觉检测提示 |
| `StructuredOutputPrompt` | 结构化输出提示 |
| `MultiLanguagePrompt` | 多语言提示 |
| `DomainSpecificPrompt` | 领域特定提示 |
| `SummaryPrompt` | 摘要提示 |
| `CriticalThinkingPrompt` | 批判性思维提示 |
| `ToolUsePrompt` | 工具使用提示 |

```python
from prompt import (
    SimpleRAGPrompt, CitedRAGPrompt, 
    ConversationalRAGPrompt, StructuredOutputPrompt
)

# 简单 RAG 提示
simple_prompt = SimpleRAGPrompt()
formatted = simple_prompt.format(
    context="检索到的上下文",
    query="用户问题"
)

# 带引用的 RAG 提示
cited_prompt = CitedRAGPrompt()
formatted = cited_prompt.format(
    context="检索到的上下文",
    query="用户问题",
    sources=["来源1", "来源2"]
)

# 结构化输出提示
structured_prompt = StructuredOutputPrompt(
    output_schema={"name": "string", "age": "integer"}
)
```

## 高级用法

### 1. 完整 RAG Pipeline

```python
from loader import PDFLoader
from chunks import TokenSplitter
from embedding import OpenAIEmbedder
from vector import ChromaStore
from retriever import HybridRetriever
from reranker import CrossEncoderReranker
from llm import OpenAILLM
from prompt import CitedRAGPrompt

class RAGPipeline:
    def __init__(self, openai_api_key: str):
        self.loader = PDFLoader()
        self.splitter = TokenSplitter(chunk_size=500, chunk_overlap=50)
        self.embedder = OpenAIEmbedder(api_key=openai_api_key)
        self.store = ChromaStore(persist_directory="./chroma_db")
        self.retriever = HybridRetriever(
            embedder=self.embedder,
            vector_store=self.store,
            vector_weight=0.7,
            keyword_weight=0.3
        )
        self.reranker = CrossEncoderReranker(
            model_name="cross-encoder/ms-marco-MiniLM-L-6-v2"
        )
        self.llm = OpenAILLM(api_key=openai_api_key)
        self.prompt = CitedRAGPrompt()
    
    def index_documents(self, file_paths: list):
        """索引文档"""
        all_chunks = []
        for path in file_paths:
            docs = self.loader.load(path)
            chunks = self.splitter.split(docs)
            all_chunks.extend(chunks)
        
        embeddings = [self.embedder.embed(c['text']) for c in all_chunks]
        self.store.add(
            texts=[c['text'] for c in all_chunks],
            embeddings=embeddings,
            metadatas=[c['metadata'] for c in all_chunks]
        )
    
    def query(self, question: str, top_k: int = 5) -> str:
        """查询"""
        # 检索
        results = self.retriever.retrieve(question, top_k=top_k * 2)
        
        # 重排序
        reranked = self.reranker.rerank(question, results, top_k=top_k)
        
        # 生成回答
        context = "\n".join([r['text'] for r in reranked])
        sources = [r['metadata'].get('source', '') for r in reranked]
        
        prompt_text = self.prompt.format(
            context=context,
            query=question,
            sources=sources
        )
        
        response = self.llm.chat([{"role": "user", "content": prompt_text}])
        return response

# 使用
pipeline = RAGPipeline(openai_api_key="your-key")
pipeline.index_documents(["doc1.pdf", "doc2.pdf"])
answer = pipeline.query("文档中提到了什么？")
```

### 2. 多模态检索

```python
from retriever import FusionRetriever, BM25Retriever, VectorRetriever
from reranker import MultiCriteriaReranker

# 创建多个检索器
bm25_retriever = BM25Retriever(documents=chunks)
vector_retriever = VectorRetriever(embedder=embedder, vector_store=store)

# 融合检索
fusion_retriever = FusionRetriever(
    retrievers=[bm25_retriever, vector_retriever],
    weights=[0.4, 0.6],
    fusion_method='rrf'
)

# 多准则重排序
reranker = MultiCriteriaReranker(
    criteria=['relevance', 'recency', 'diversity'],
    weights=[0.5, 0.3, 0.2]
)
```

### 3. 异步处理

```python
import asyncio
from llm import OpenAILLM

async def process_queries(queries: list, llm):
    """批量异步处理查询"""
    tasks = [llm.achat([{"role": "user", "content": q}]) for q in queries]
    responses = await asyncio.gather(*tasks)
    return responses

# 使用
llm = OpenAILLM(api_key="your-key")
responses = asyncio.run(process_queries(["问题1", "问题2"], llm))
```

## API 参考

详细 API 文档请参考各模块的源代码：

- `loader/` - 文档加载器
- `chunks/` - 文本分块器
- `embedding/` - 嵌入模型
- `vector/` - 向量存储
- `retriever/` - 检索器
- `reranker/` - 重排序器
- `llm/` - 大语言模型
- `prompt/` - 提示词模板
- `evaluate/` - 评估工具
- `generator/` - 生成器
- `utils/` - 工具函数

## 许可证

MIT License
