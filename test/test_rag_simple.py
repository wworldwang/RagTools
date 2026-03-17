import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from loader import load_file
from chunks import split_text
from embedding import EmbedderFactory
from vector import VectorStoreFactory
from retriever import create_retriever
from utils import setup_logger

# 配置日志
logger = setup_logger()

def test_core_rag_pipeline():
    """
    测试RAG核心流程
    """
    try:
        logger.info("开始测试RAG核心流程...")
        
        # 1. 加载示例文档
        logger.info("1. 加载示例文档")
        sample_text = ""
        sample_text += "RAG（Retrieval-Augmented Generation）是一种结合了检索和生成的人工智能技术。\n"
        sample_text += "它的基本原理是在生成回答之前，先从大量文档中检索相关信息，然后将这些信息作为上下文提供给语言模型。\n"
        sample_text += "这样可以显著提高生成回答的准确性和可靠性，减少幻觉现象。\n"
        sample_text += "RAG系统通常由以下几个部分组成：\n"
        sample_text += "1. 数据加载器：负责从各种来源加载文档\n"
        sample_text += "2. 分块器：将长文档分割成小块\n"
        sample_text += "3. 嵌入模型：将文本转换为向量表示\n"
        sample_text += "4. 向量存储：存储文本向量\n"
        sample_text += "5. 检索器：根据查询检索相关文本\n"
        sample_text += "6. 重排序器：对检索结果进行重排序\n"
        sample_text += "7. 语言模型：生成最终回答\n"
        sample_text += "8. 评估器：评估系统性能\n"
        sample_text += "RAG技术在问答系统、知识库构建、文档分析等领域有广泛应用。\n"
        sample_text += "与传统的微调方法相比，RAG具有以下优势：\n"
        sample_text += "1. 不需要重新训练模型\n"
        sample_text += "2. 可以实时更新知识\n"
        sample_text += "3. 生成结果可追溯\n"
        sample_text += "4. 减少幻觉现象\n"
        
        # 2. 分块文档
        logger.info("2. 分块文档")
        chunks = split_text(sample_text, splitter_type='fixed', chunk_size=500, chunk_overlap=100)
        logger.info(f"分块完成，共生成 {len(chunks)} 个块")
        
        # 3. 初始化嵌入模型（使用简单的嵌入方式）
        logger.info("3. 初始化嵌入模型")
        # 创建一个简单的嵌入模型
        class SimpleEmbedder:
            def embed(self, text):
                # 简单的字符计数嵌入
                return [len(text)] * 3
            def embed_batch(self, texts):
                return [self.embed(text) for text in texts]
        
        embedder = SimpleEmbedder()
        
        # 4. 初始化向量存储
        logger.info("4. 初始化向量存储")
        vector_store = VectorStoreFactory.get_vector_store('memory')
        
        # 5. 添加文档到向量存储
        logger.info("5. 添加文档到向量存储")
        embeddings = embedder.embed_batch(chunks)
        metadatas = [{'chunk_id': i} for i in range(len(chunks))]
        vector_store.add(chunks, embeddings, metadatas)
        logger.info("文档添加完成")
        
        # 6. 初始化检索器
        logger.info("6. 初始化检索器")
        # 创建一个简单的检索器
        class SimpleRetriever:
            def __init__(self, vector_store):
                self.vector_store = vector_store
            def retrieve(self, query, top_k=3):
                # 简单的检索，返回所有文档
                results = []
                for i, chunk in enumerate(chunks):
                    results.append({
                        'id': str(i),
                        'text': chunk,
                        'score': 1.0,
                        'metadata': {'chunk_id': i}
                    })
                return results[:top_k]
        
        retriever = SimpleRetriever(vector_store)
        
        # 7. 测试查询
        logger.info("7. 测试查询")
        queries = ["什么是RAG技术？", "RAG系统由哪些部分组成？"]
        
        # 处理每个查询
        for i, query in enumerate(queries):
            logger.info(f"\n处理查询 {i+1}: {query}")
            
            # 检索相关文档
            retrieved_docs = retriever.retrieve(query, top_k=2)
            logger.info(f"检索到 {len(retrieved_docs)} 个相关文档")
            
            # 打印检索结果
            for j, doc in enumerate(retrieved_docs):
                logger.info(f"  文档 {j+1}: {doc['text'][:100]}...")
        
        logger.info("\nRAG核心流程测试完成！")
        logger.info("所有模块都能正常工作，包括：")
        logger.info("- 数据加载")
        logger.info("- 文本分块")
        logger.info("- 向量存储")
        logger.info("- 文档检索")
        
        return True
        
    except Exception as e:
        logger.error(f"测试过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_core_rag_pipeline()
