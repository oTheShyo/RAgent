"""嵌入模型抽象层 -- 支持 OpenAI 和本地模型（含中文）。

设计思路:
- 统一接口: 所有 embedding 模型实现相同的 embed() 方法
- 本地优先: 对于中文场景，推荐使用 BGE 系列模型
- 批处理: 支持批量 embedding 以减少 API 调用次数

支持的模型:
- OpenAI:    text-embedding-3-small / text-embedding-3-large
- 本地模型:  BAAI/bge-large-zh-v1.5, text2vec-large-chinese
"""
from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np


class BaseEmbedding(ABC):
    """Embedding 模型抽象基类。"""

    @abstractmethod
    def embed(self, texts: List[str]) -> List[List[float]]:
        """将文本列表转换为向量列表。"""
        ...

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """将单个查询文本转换为向量。"""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """返回向量维度。"""
        ...

    @staticmethod
    def _batch(texts: List[str], batch_size: int = 32):
        """将文本列表切分为批次。"""
        for i in range(0, len(texts), batch_size):
            yield texts[i:i + batch_size]


class OpenAIEmbedding(BaseEmbedding):
    """OpenAI Embedding 模型。

    Args:
        model:       模型名称，默认 text-embedding-3-small。
        api_key:     OpenAI API key，默认从环境变量 OPENAI_API_KEY 读取。
        base_url:    API 地址，支持代理或兼容接口。
        batch_size:  批量大小。
    """

    def __init__(
        self,
        model: str = "text-embedding-3-small",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        batch_size: Optional[int] = None,
    ):
        if batch_size is None:
            batch_size = int(os.getenv("RAG_EMBEDDING_BATCH_SIZE", "20"))
        self.model = model
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        self.base_url = base_url or os.getenv("OPENAI_BASE_URL")
        self.batch_size = batch_size

        # 延迟导入，避免强依赖
        from openai import OpenAI
        self._client = OpenAI(
            api_key=self.api_key,
            base_url=self.base_url,
        )

    @property
    def dimension(self) -> int:
        env_dim = os.getenv("RAG_EMBEDDING_DIMENSION")
        if env_dim:
            return int(env_dim)
        return 1536 if "small" in self.model else 3072

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        all_embeddings: List[List[float]] = []

        for batch in self._batch(texts, self.batch_size):
            resp = self._client.embeddings.create(
                model=self.model,
                input=batch,
            )
            for item in resp.data:
                all_embeddings.append(item.embedding)

        return all_embeddings

    def embed_query(self, query: str) -> List[float]:
        return self.embed([query])[0]


class LocalEmbedding(BaseEmbedding):
    """本地 Embedding 模型 -- 基于 sentence-transformers。

    推荐中文模型:
    - BAAI/bge-large-zh-v1.5  (1024 维，综合性能最好)
    - shibing624/text2vec-base-chinese  (768 维，轻量)

    推荐英文模型:
    - BAAI/bge-large-en-v1.5
    - all-MiniLM-L6-v2

    Args:
        model_name:  模型名称或路径。
        device:      运行设备 'cpu' / 'cuda'。
        normalize:   是否对向量做 L2 归一化（BGE 系列推荐开启）。
        batch_size:  批量大小。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-large-zh-v1.5",
        device: str = "cpu",
        normalize: bool = True,
        batch_size: int = 32,
    ):
        self.model_name = model_name
        self.device = device
        self.normalize = normalize
        self.batch_size = batch_size
        self._model = None  # 延迟加载

    def _load_model(self):
        """延迟加载模型，首次调用时才加载。"""
        if self._model is not None:
            return

        from sentence_transformers import SentenceTransformer
        self._model = SentenceTransformer(
            self.model_name,
            device=self.device,
        )

    @property
    def dimension(self) -> int:
        self._load_model()
        return self._model.get_sentence_embedding_dimension()

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []

        self._load_model()

        # BGE-zh-v1.5 检索时仅查询需指令前缀，语料文档不加前缀
        embeddings = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=self.normalize,
            show_progress_bar=False,
        )

        return embeddings.tolist()

    def embed_query(self, query: str) -> List[float]:
        self._load_model()

        # BGE 查询需要加指令前缀
        if "bge" in self.model_name.lower():
            query = f"为这个句子生成表示以用于检索相关文章：{query}"

        embedding = self._model.encode(
            [query],
            normalize_embeddings=self.normalize,
        )
        return embedding[0].tolist()


def create_embedding(
    provider: str = "openai",
    model_name: Optional[str] = None,
    **kwargs,
) -> BaseEmbedding:
    """工厂函数：根据 provider 创建 embedding 实例。

    Args:
        provider:  'openai' / 'local'。
        model_name: 模型名称，默认值取决于 provider。
        **kwargs:   传递给具体类的额外参数。

    Returns:
        BaseEmbedding 实例。
    """
    if provider == "openai":
        emb_api_key = kwargs.pop("api_key", None) or os.getenv("RAG_EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY")
        emb_base_url = kwargs.pop("base_url", None) or os.getenv("RAG_EMBEDDING_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        kwargs.pop("device", None)
        emb_model = model_name or os.getenv("RAG_EMBEDDING_MODEL") or "text-embedding-3-small"
        return OpenAIEmbedding(
            model=emb_model,
            api_key=emb_api_key,
            base_url=emb_base_url,
            **kwargs,
        )
    elif provider == "local":
        return LocalEmbedding(
            model_name=model_name or "BAAI/bge-large-zh-v1.5",
            **kwargs,
        )
    else:
        raise ValueError(
            f"不支持的 embedding provider: {provider}。可选: openai, local"
        )
