from abc import ABC, abstractmethod
from typing import List, Dict, Any
import numpy as np

class BaseEmbedder(ABC):
    @abstractmethod
    def embed(self, text: str) -> List[float]:
        pass
    
    @abstractmethod
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        pass

class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = 'all-MiniLM-L6-v2'):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
        except ImportError:
            raise ImportError("Please install sentence-transformers: pip install sentence-transformers")
    
    def embed(self, text: str) -> List[float]:
        return self.model.encode(text).tolist()
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(texts).tolist()

class OpenAIEmbedder(BaseEmbedder):
    def __init__(self, model: str = 'text-embedding-3-small', api_key: str = None):
        try:
            import openai
            if api_key:
                openai.api_key = api_key
            self.model = model
        except ImportError:
            raise ImportError("Please install openai: pip install openai")
    
    def embed(self, text: str) -> List[float]:
        import openai
        response = openai.embeddings.create(input=text, model=self.model)
        return response.data[0].embedding
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        import openai
        response = openai.embeddings.create(input=texts, model=self.model)
        return [item.embedding for item in response.data]

class HuggingFaceEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = 'BAAI/bge-small-en-v1.5'):
        try:
            from transformers import AutoModel, AutoTokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
        except ImportError:
            raise ImportError("Please install transformers: pip install transformers")
    
    def embed(self, text: str) -> List[float]:
        return self.embed_batch([text])[0]
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        inputs = self.tokenizer(texts, padding=True, truncation=True, return_tensors='pt')
        with self.tokenizer.no_grad():
            outputs = self.model(**inputs)
        # 使用 [CLS] token 的嵌入作为句子嵌入
        embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
        # 归一化
        embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)
        return embeddings.tolist()

class EmbedderFactory:
    @staticmethod
    def get_embedder(embedder_type: str, **kwargs) -> BaseEmbedder:
        if embedder_type == 'sentence-transformer':
            return SentenceTransformerEmbedder(**kwargs)
        elif embedder_type == 'openai':
            return OpenAIEmbedder(**kwargs)
        elif embedder_type == 'huggingface':
            return HuggingFaceEmbedder(**kwargs)
        else:
            raise ValueError(f"Unsupported embedder type: {embedder_type}")

def create_embedder(embedder_type: str, **kwargs) -> BaseEmbedder:
    return EmbedderFactory.get_embedder(embedder_type, **kwargs)
